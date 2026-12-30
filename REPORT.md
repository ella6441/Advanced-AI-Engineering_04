# דוח: Token Economics לסוכן המחקר

**שם:** אלה בליטי

כל המדידות: 30 משימות × 3 ניסיונות, `LLM_BACKEND=sim`, prompt `v4`. ה־dataset הוא `research/ofek-regression` ב־Langfuse: 20 המשימות של הערכה ו־10 המשימות שלי משיעור 4 (`m01`–`m10`).

## חלק 1: לפני השינוי

| | baseline |
|---|---|
| עלות לתשובה ($) | **0.0160** |
| p50 / p95 (שניות) | **9.1 / 13.9** |
| task_pass_rate | **0.87** |

**כמה קריאות למודל יש בריצה טיפוסית, ולמה ה־input של הקריאה האחרונה גדול מזה של הראשונה?**
בריצה טיפוסית יש 3 קריאות: (1) `search`, (2) `fetch` של המסמכים שנמצאו, (3) כתיבת התשובה. דוגמה מ־s01:

| קריאה | הודעות בבקשה | input tokens |
|---|---|---|
| 1 | 1 | 974 |
| 2 | 3 | 1,413 |
| 3 | 5 | 2,954 |

ה־API לא זוכר כלום בין קריאות, ולכן כל קריאה שולחת מחדש את כל מה שקדם לה: tools, system prompt (כולל קטלוג המסמכים), השאלה, וכל תוצאות הכלים. הקריאה האחרונה נושאת גם את המסמכים המלאים שנפתחו ב־`fetch`, ולכן היא הגדולה ביותר. בלי cache משלמים על ה־prefix הזה מחיר מלא שלוש פעמים בכל ריצה.

**אם הסוכן עונה על 2,000 שאלות ביום, כמה זה עולה בחודש?**
2,000 × 30 × $0.0160 ≈ **$960 בחודש** (כ־$11,500 בשנה). עם התצורה שנבחרה (`routed`, ‏$0.0055): ≈ **$328 בחודש**.

## חלק 2: Prompt caching

| | baseline | cached-before-fix | cached |
|---|---|---|---|
| עלות לתשובה ($) | 0.0160 | 0.0125 (‎−22%) | **0.0103 (‎−36%)** |
| cache (חלק ה־input מה־cache) | 0% | 47% | **64%** |
| prefix | 0% | **0%** | **99%** |
| p50 / p95 | 9.1 / 13.9 | 8.7 / 13.5 | 8.6 / 13.4 |

**מה הפעלתי (2a):** ב־`build_request` ב־`research/llm.py`, כשיש `cache=True`:
1. `req["system"]` הופך לרשימה עם בלוק טקסט אחד שנושא `cache_control: {"type": "ephemeral"}`. זה breakpoint מפורש אחרי tools + system.
2. `req["cache_control"] = {"type": "ephemeral"}` ברמת הבקשה (automatic caching). הוא מסמן את הבלוק האחרון, כך שכל סבב בלולאה קורא מה־cache את כל השיחה עד עכשיו.

**מה שבר את ה־cache, איך מצאתי ואיך תיקנתי:**
אחרי 2a העמודה `cache` עלתה ל־47%, אבל `prefix` נשארה 0%. כלומר הקריאה הראשונה בריצה אף פעם לא קראה מה־cache, ורק הסבבים בתוך אותה ריצה נהנו ממנו. ב־`research/prompts.py` הפונקציה `system_prompt` שמה את `header(run_id)` **בתחילת** ה־system prompt: `מזהה ריצה: <run_id> · <תאריך ושעה>`. ה־cache מתאים prefix בדיוק מההתחלה, ולכן שורה ראשונה שמשתנה בכל ריצה (מזהה אקראי + שעה עד השנייה) מבטלת את ההתאמה של כל מה שאחריה. כל ריצה כתבה ל־cache system prompt חדש (כתיבה עולה פי 1.25 מ־input רגיל), ואף ריצה אחרת לא קראה אותו.

התיקון: ה־header עבר מה־system prompt לסוף ההודעה הראשונה של המשתמש (`first_message`), אחרי השאלה: `"<שאלה>\n\n(מזהה ריצה: … · …)"`. עכשיו tools + system זהים בכל ריצה, ונקראים מה־cache כבר בקריאה הראשונה (prefix 99%). צוות הלוגים לא איבד מידע: מזהה הריצה והשעה עדיין נשלחים למודל ומופיעים ב־trace, רק אחרי ה־breakpoint. בדוגמה מ־s01: בריצה השנייה הקריאה הראשונה קוראת 945 tokens מה־cache וכותבת רק 29 (השאלה וה־header).

**למה ה־cache חסך הרבה כסף ומעט זמן?**
- **כסף:** קריאה מה־cache עולה 10% מ־input רגיל, ו־64% מה־input נקרא ממנו. ה־input הוא רוב החשבון, כי ה־prefix נשלח מחדש בכל סבב.
- **זמן:** רוב הזמן הולך על **כתיבת ה־output** ועל הכלים, לא על קריאת ה־input. ‏Sonnet כותב 75 tokens לשנייה, ולכן כ־350 tokens של output בריצה הם כ־4.5 שניות. עיבוד של כ־5,000 tokens של input לוקח רק כ־0.6 שניות (0.12 ש׳ לכל 1,000 tokens). ה־cache מאיץ פי 10 רק את החלק הקטן הזה, ולכן p50 ירד מ־9.1 ל־8.6 שניות בלבד.

## חלק 3: Model routing

| | cached | haiku | opus | routed | cascade |
|---|---|---|---|---|---|
| עלות לתשובה ($) | 0.0103 | 0.0005 | 0.0206 | **0.0055** | 0.0040 |
| p95 | 13.4 | 5.6 | 19.9 | **13.4** | 18.6 |
| task_pass_rate | 0.87 | 0.77 | 0.87 | **0.90** | 0.90 |
| חלק התשובות מ־Haiku | 0% | 100% | 0% | **57%** | 74% |

**באילו קטגוריות Haiku נכשל?**
ב־**synthesis**: ירד מ־1.00 ל־0.50 (y01, m05). ב־**stale**: ירד מ־1.00 ל־0.60 (t01, m07). ב־single, ‏no_source ו־seo_bait הוא שווה ל־Sonnet, ובאחת מההשוואות (m04) הוא אפילו עבר במקום שבו Sonnet נכשל.

שתי משימות שקראתי ב־`runs/haiku.json`:
- **t01**, "מה המחיר של אופק E5 בגימור בסיסי?" (stale): Haiku ציטט גם את מחירון 2025 (179,900) וגם את `price-list-2024`, שהוחלף (174,900). המחיר הישן נכנס לתשובה ונתפס ב־`must_not_say` וב־`no_superseded`. זו בדיוק הטעות המדומה: בחצי מהמקרים Haiku לא שם לב לכלל "בתוקף".
- **y01**, "כמה עולה אופק E5 בגימור בסיסי, כמה עולה עמדת טעינה ביתית, ולכמה זמן הסוללה באחריות?" (synthesis): Haiku חיפש את השאלה כיחידה אחת ופתח רק את קטלוג האביזרים. התשובה כוללת את מחיר עמדת הטעינה (ועוד כבל שלא נשאל עליו), בלי מחיר הרכב ובלי האחריות על הסוללה (`missing vital: n1, n3`). הוא מתעלם מ"כל חלקי השאלה".

**האם Opus שווה את המחיר?** לא. הוא עולה פי 2 מ־Sonnet עם cache, ה־p95 שלו (19.9 ש׳) עובר את מגבלת 15 השניות, וה־pass rate זהה (0.87). אותן 4 משימות נכשלות בשניהם, כי הבעיה בהן היא בנתונים ובשאלה, לא בגודל המודל.

**כללי ה־router שלי, ולמה כל כלל** (`research/router.py`, `route`, רק על טקסט השאלה):
1. **שאלה מרובת חלקים → Sonnet.** אם `split_parts(question)` מחזירה יותר מחלק אחד (פסיקים, "ו־כמה / ו־מה / ו־לכמה…"). זו הסיבה לכישלון ב־synthesis: Haiku עונה רק על חלק אחד.
2. **נושא שיש לו גרסה שהוחלפה → Sonnet**, אלא אם השאלה עצמה מזכירה שנה. במאגר יש בדיוק שני מסמכים עם `status: superseded`: מחירון 2024 ומדיניות אחריות 2023. לכן שאלה על מחיר, עלות, דמי הובלה, תוספת או אחריות (`מחיר|עולה|עלות|דמי|תוספת|אחריות`) חשופה לטעות ה־stale של Haiku. כששואלים במפורש על שנה (c01, ‏m04), המסמך הישן הוא התשובה הנכונה, ואין מה לפספס.
3. **כל השאר → Haiku:** עובדה אחת, מפרט, קוד התרעה, שאלות שאין להן מקור. שם Haiku עובד כמו Sonnet, וזול פי 20.

התוצאה: 57% מהשאלות על Haiku, וכל הקטגוריות ברמה של `cached` או מעליה (comparison עלה מ־0.67 ל־0.83 בזכות m04).

**הבדיקות ב־cascade, וכמה שאלות עברו ל־Sonnet** (`needs_escalation`, רק על מה שהריצה רשמה):
1. ציטוט של מסמך שלא קיים או שלא נפתח ב־`fetch` → Sonnet.
2. ציטוט של מסמך `superseded`, כשהשאלה לא מזכירה שנה → Sonnet.
3. שאלה מרובת חלקים שבה מספר הטענות המצוטטות (כולל "לא מצאתי מקור רשמי") קטן ממספר החלקים, או שיש פחות משני מקורות → Sonnet.
4. אין ציטוטים ואין הודעת "לא מצאתי" → Sonnet.

**26% מהריצות עברו ל־Sonnet** (10 משימות: t01, ‏t02, ‏t03 ו־m07 בגלל מסמך שהוחלף. y01, ‏y02, ‏y03, ‏m05, ‏s03 ו־m02 בגלל שאלה מרובת חלקים). האיכות זהה ל־`routed` והעלות נמוכה יותר (‎$0.0040), אבל שאלה שעברה ל־Sonnet שילמה פעמיים גם בזמן: p95 קפץ ל־18.6 שניות, מעל המגבלה.

## חלק 4: ההחלטה

הפלט של `compare_configs.py baseline cached haiku opus routed cascade --max-p95 15`:

```
config                $/task  vs ref    p50    p95  cache  haiku  escal    pass vital  grnd no_fab
baseline           $  0.0160     +0%   9.1s  13.9s     0%     0%     0%    0.87  0.85  0.92   0.83
cached             $  0.0103    -36%   8.6s  13.4s    64%     0%     0%    0.87  0.85  0.92   0.83
haiku              $  0.0005    -97%   4.3s   5.6s    66%   100%     0%    0.77  0.79  0.90   0.83
opus               $  0.0206    +29%  12.6s  19.9s    64%     0%     0%    0.87  0.85  0.93   0.83
routed             $  0.0055    -66%   4.9s  13.4s    64%    57%     0%    0.90  0.86  0.91   0.83
cascade            $  0.0040    -75%   4.4s  18.6s    65%    74%    26%    0.90  0.86  0.90   0.83

The decision
  baseline                     allowed
  cached                       allowed
  haiku              ◆ Pareto  out: pass rate 0.77 < 0.87 − 0.03; category drop: stale 1.00→0.60, synthesis 1.00→0.50
  opus                         out: p95 19.9s > 15.0s
  routed                       allowed
  cascade            ◆ Pareto  out: p95 18.6s > 15.0s

→ routed: the cheapest allowed configuration, 66% cheaper than baseline.
```

**איזו תצורה בחרתי, וכמה היא חוסכת?** **`routed`**: prompt caching מתוקן ו־router לפי כללים. ‏$0.0055 לתשובה במקום $0.0160, כלומר **66% פחות**, מעבר ליעד של 50% של צוות הכספים (≈$630 חיסכון בחודש ב־2,000 שאלות ביום). האיכות לא ירדה (pass 0.87 ← 0.90), ‏p50 ירד מ־9.1 ל־4.9 שניות, ו־p95 נשאר 13.4. ‏`cascade` זול יותר, אבל נפסל על p95. אם מגבלת הזמן הייתה מתרופפת, הוא היה המועמד הבא.

**מה הייתי בודקת לפני פרודקשן עם Claude אמיתי:**
- **שה־cache באמת עובד:** ב־Langfuse, ‏`cache_read_input_tokens > 0` כבר בקריאה הראשונה של ריצות עוקבות. צריך גם לוודא שה־prefix (tools + system + קטלוג) עובר את המינימום של המודל: ל־Haiku המינימום גבוה יותר, ומתחתיו אין cache ואין שגיאה. ה־cache נפרד לכל מודל, ולכן ב־router מתחממים שני caches.
- **שה־TTL של 5 דקות מתאים לתנועה:** ב־2,000 שאלות ביום יש בממוצע שאלה כל 43 שניות, אבל בלילה ה־cache יפוג. כדאי למדוד את ה־hit rate בפועל לפי שעה.
- **שה־Haiku האמיתי נכשל באותם מקומות:** הטעויות במודל המדומה כתובות בקוד. צריך להריץ את `haiku` ואת `routed` על Claude אמיתי (קודם `--only` ו־`--trials 1`) ולבדוק לפי קטגוריה. ייתכן שיש קטגוריות נוספות שבהן Haiku חלש.
- **שהכללים של ה־router מכסים ניסוחים אמיתיים של מנהלים**, לא רק את ה־dataset: "מחירון", "כמה זה יעלה לי", שאלות באנגלית. כדאי לרשום ב־trace איזה כלל הפעיל את ה־routing, ולדגום שאלות שהלכו ל־Haiku.
- **p95 אמיתי:** זמן הכלים והרשת לא מדומה. צריך למדוד ולוודא שהשער על 15 שניות עדיין עובר.

**קישור להשוואת ה־experiments ב־Langfuse:**
https://cloud.langfuse.com/project/cmx3rb5wu02j0ad0jm12u6f3m/experiments/results?baseline=78eed57c871de3f1 (baseline כ־reference. בדף ההשוואה מוסיפים את `cached-before-fix`, ‏`cached`, ‏`haiku`, ‏`opus`, ‏`routed`, ‏`cascade`).

כל experiment בנפרד:
- baseline: https://cloud.langfuse.com/project/cmx3rb5wu02j0ad0jm12u6f3m/experiments/results?baseline=78eed57c871de3f1
- cached-before-fix: https://cloud.langfuse.com/project/cmx3rb5wu02j0ad0jm12u6f3m/experiments/results?baseline=be61378c37373c3d
- cached: https://cloud.langfuse.com/project/cmx3rb5wu02j0ad0jm12u6f3m/experiments/results?baseline=d70ae45c7ffdbabc
- haiku: https://cloud.langfuse.com/project/cmx3rb5wu02j0ad0jm12u6f3m/experiments/results?baseline=f697299d03f8266e
- opus: https://cloud.langfuse.com/project/cmx3rb5wu02j0ad0jm12u6f3m/experiments/results?baseline=eaff1731569d4a26
- routed: https://cloud.langfuse.com/project/cmx3rb5wu02j0ad0jm12u6f3m/experiments/results?baseline=f9e0f4303cfe1484
- cascade: https://cloud.langfuse.com/project/cmx3rb5wu02j0ad0jm12u6f3m/experiments/results?baseline=692a518139eaf9ab

## חלק 5 (אתגר): שער תקציב

המימוש, ב־`check` שב־`gate.py`: לכל כלל בחלק `perf` של `thresholds.json`, ערך חסר ב־`summary["perf"]` הוא כישלון (fail closed), וגם ערך מעל `max`.

- **הפלט של `gate.py --config baseline`, השורה שחסמה:**
  `| cost_per_task | 0.01602 ❌ | ≤ 0.008 |`
  `GATE FAILED: vital_covered: 0.847 < 0.85; task_pass_rate: 0.867 < 0.9; cost_per_task: 0.01602 > 0.008`
  (על ה־dataset שלי, ה־baseline נחסם גם על איכות. ‏`routed` עובר את שניהם.)
- **`gate.py --config routed --approve`:** עבר. ‏`cost_per_task` ‏0.005462, ‏`latency_p95` ‏13.41, ‏`task_pass_rate` ‏0.900. נשמר `baseline.json`: 27 מתוך 30 משימות עברו ב־`routed`.
- הקוד של שיעור 5 נמצא בענף `lesson-05` בריפו של שיעור 4, ושני ה־PRs פתוחים מולו (`main` נשאר הגרסה שהוגשה בשיעור 4).
- **PR שעבר** (`ACTIVE = "routed"`): https://github.com/ella6441/Advanced-AI-Engineering_04/pull/3. הבדיקה `research-agent-gate / gate` עברה ✅.
- **PR שנחסם** (`ACTIVE = "haiku"`): https://github.com/ella6441/Advanced-AI-Engineering_04/pull/4. נחסם על איכות: `must_not_say` ‏0.922 < 0.95, ‏`vital_covered` ‏0.792 < 0.85, ‏`task_pass_rate` ‏0.767 < 0.9, ועל regression מול ה־baseline המאושר: `passed in routed (approved), fail now: y01, t01, m05, m07`. ‏`cost_per_task` ו־`latency_p95` עוברים. כלומר שער התקציב לבד היה מאשר את Haiku, וזו בדיוק הסיבה שהוא רץ לצד שער האיכות.
