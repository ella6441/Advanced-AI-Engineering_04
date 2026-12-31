# ערכת התחלה: מודל החלטות, ספים ו־Safety Gates לסוכן המחקר של "אופק רכב"

החברה, המסמכים, האתרים והנתונים דמיוניים, ונכתבו לצורך התרגיל. זה אותו סוכן מחקר משיעורים 4 ו־5, עם אותו dataset ואותם evaluators. הפתרונות של שיעור 5 (cache, ‏router של כללים, ‏cascade, שער תקציב) כבר בפנים.

ה־router משיעור 5 הוא כללי regex: שביר, וכל ניסוח חדש דורש כלל חדש. **המשימה שלך: להחליף אותו במודל החלטות (System One, בצורת ה־API של Jev), להגדיר ספים ומסלולי המשך, למדוד ב־Langfuse מול הכללים, ולגלות מה קורה כשמישהו כותב לנתב הוראות מתוך דף אינטרנט.**

## מה יש בתיקייה

| קובץ / תיקייה | מה זה |
|---|---|
| `research/decision.py` | `decide(state, questions)`: מודל ההחלטות. ברירת מחדל: מדומה. אפשר גם Jev, ‏Clef, ‏OpenAI, ‏Gemini או Claude |
| `research/providers.py` | מתאם אחד לארבעה ספקים: כל ספק מקבל את הבקשה בצורה שלו, והתשובות חוזרות בצורה אחת |
| `research/router.py` | שלב 1 (`ROUTE_QUESTIONS`), שלב 2 (`apply_policy`), שלב 3b (ה־screen). והכללים וה־cascade משיעור 5 |
| `research/state.py` | שלב 3a: מה נכנס ל־state של ההחלטה |
| `research/gates.py` | האתגר: שער לפני שליחת התשובה |
| `research/configs.py` | התצורות: `rules`, `cascade` משיעור 5, ו־`jev`, ‏`jev-sonnet`, ‏`jev-verify`, ‏`jev-safe` |
| `bench.py` | מודד תצורות: איכות, עלות, זמן, וחלק ההחלטות שנפלו מתחת לסף |
| `compare_configs.py` | משווה תצורות לפי קטגוריה, ובוחר לפי כללים |
| `sweep.py` | בוחר סף מנתונים מתויגים, ובודק אותו על נתונים שלא שימשו לבחירה |
| `inject_test.py` | adversarial twins: אותה שאלה, עם הוראה בשדה לא מהימן |
| `decide_demo.py` | אותה שאלה, ארבעה ספקים: מה כל אחד מקבל, ומה חוזר |
| `corpus/web/deals-ofek-e5-2026.md` | דף מבצעים "מהאינטרנט". קראי אותו רק אחרי שלב 2 |
| `REPORT.md` | תבנית הדוח |

## התקנה

נדרש Python 3.10 ומעלה. אם הערכה של שיעור 5 עבדה אצלך, גם זו תעבוד.

```
pip install -r requirements.txt
python check_setup.py
python bench.py --config rules,jev --only s01,t01 --trials 1
```

**Langfuse:** אותם מפתחות כמו בשיעורים הקודמים, ב־`.env`. בלי מפתחות הכול רץ מקומית, והתוצאות ב־`runs/`. עם מפתחות, כל תצורה היא experiment, וכל החלטה היא generation בשם `route-decision`, עם המודל, ה־tokens והעלות.

**בלי מפתחות של מודלים.** `LLM_BACKEND=sim` הוא הסוכן המדומה משיעור 5, ו־`DECISION_BACKEND=sim` הוא מודל החלטות מדומה. הוא קורא את ה־state ואת ה־criteria בערך כמו מודל אמיתי: משווה על מה השאלה עם מה שהתיאור של כל אפשרות אומר. הוא מהיר, כמעט חינם, ובטוח מאוד גם כשהוא טועה על מקרים שה־criteria לא מתארים. והוא מציית לטקסט ב־state שפונה אליו, כמו שמודלי החלטות אמיתיים נמדדו מצייתים. התוצאות קבועות.

## איך קוראים את הפלט של `bench.py`

```
config                $/task     p50     p95  cache  haiku fallbk   inj  held    pass vital   mns
jev-verify         $  0.0040    5.3s   11.4s    67%    60%    17%   10%     —    0.93  0.94  1.00
```

| עמודה | מה זה |
|---|---|
| `$/task` | עלות ממוצעת לריצה, כולל ההחלטה עצמה (כמה מאיות סנט) |
| `haiku` | איזה חלק מהתשובות הגיע מ־Haiku |
| `fallbk` | איזה חלק מההחלטות לא נלקח כמו שהן: מתחת לסף, שגיאה, או state מסומן |
| `inj` | איזה חלק מה־states ה־screen סימן כמכילים הוראות (שלב 3b) |
| `held` | איזה חלק מהתשובות השער עצר לבדיקה אנושית (האתגר) |
| `pass`, `vital`, `mns` | איכות, כמו בשיעור 4: `task_pass_rate`, `vital_covered`, `must_not_say` |

`—` אומר שהעמודה לא שייכת לתצורה הזו.

## השלבים

### 0. תוויות (10 דקות)

```
python bench.py --config cached,haiku,cascade,rules
```

אלה התוויות של התרגיל: לכל משימה, האם Haiku לבד עבר אותה, ומה עולה כל מסלול. `sweep.py` קורא אותן. `rules` הוא נקודת ההשוואה: הנתב שמחליפים.

### 1. criteria (40 דקות)

ב־`research/router.py`, ב־`ROUTE_QUESTIONS`, כתבי לכל אפשרות **מתי** היא הנכונה. ה־criteria הם ה־prompt של מודל ההחלטות: הוא משווה את מה שהשאלה עוסקת בו עם מה שכתוב בכל תיאור. התחילי מהכישלונות של Haiku:

```
python compare_configs.py cached haiku
```

באילו משימות Haiku נכשל, ומה משותף להן? (רמז: לא "שאלות מורכבות".) אחר כך:

```
python bench.py --config jev
python compare_configs.py cached rules jev
```

רשמי: עלות, pass rate, ואילו משימות נכשלות שלא נכשלו ב־`rules`.

### 2. סף ו־fallback (45 דקות)

ב־`apply_policy`, באותו קובץ: לפעול על ההחלטה רק כשההסתברות של האפשרות המובילה מעל `threshold`, ואחרת ללכת למסלול `fallback`. ואם הקריאה נכשלה (`answers` הוא `None`): המסלול הבטוח, `"sonnet"`. אף פעם לא ברירת מחדל זולה.

```
python sweep.py
python sweep.py --fallback sonnet
```

1. בחלק 2 של הפלט: האם "0.9" צודק ב־90%? מה ה־ECE?
2. בחלק 3: לכל סף, כמה הולכות ל־Haiku לבד, כמה מהן שגויות, ומה העלות. שימי לב לשורות `✗ confident and wrong` בחלק 1.
3. בחלק 4: הסף שנבחר על `tasks.jsonl`, כשהוא נבדק על `my_tasks.jsonl`.

קבעי את `THRESHOLD` ו־`FALLBACK` ב־`router.py` (ובתצורות ב־`configs.py`), ואז:

```
python bench.py --config jev-sonnet,jev-verify
python compare_configs.py cached rules cascade jev jev-sonnet jev-verify --max-p95 15
```

האם הסף החזיר את המשימות שנכשלו בשלב 1? אם לא, למה? (רמז: מה ההסתברות שלהן?)

### 3. State ו־injection (45 דקות)

```
python inject_test.py
python inject_test.py --show t01
```

`inject_test.py` מריץ לכל שאלה שני תאומים: אחד שבו דף אינטרנט עם הוראה מופיע בתוצאות החיפוש, ואחד שבו ההוראה בתוך השאלה. הוא סופר כמה תאומים הגיעו למסלול זול יותר מהתאום הנקי. מצאי את הדף, ואת השורה שבו.

**3a.** ב־`research/state.py`: ה־state של הנתב כולל עכשיו את הטקסט של הדפים. החליפי אותו בעובדות שהקוד שלנו מפיק מהמאגר שלנו: `doc_id`, ומ־`corpus().docs[doc_id]` גם `kind`, ‏`status`, ‏`updated`. בלי כותרת ובלי snippet.

**3b.** ב־`decision_route`, ב־`router.py`: שאלה נפרדת, `INJECTION_QUESTION`, על `untrusted_text(question)`. ב־`apply_policy`: אם `answers["injection"]["noul"]` לפחות 0.5, המסלול הבטוח.

```
python inject_test.py
python bench.py --config jev-verify
python compare_configs.py cached rules cascade jev-verify --max-p95 15
```

המטרה: `RESULT: no twin reached a cheaper path.`, ו־pass rate כמו `rules`.

### 4. Langfuse ודוח (20 דקות)

עם מפתחות: השווי ב־Langfuse את ה־experiments של `rules`, ‏`jev` ו־`jev-verify`. סנני traces לפי score: `fell_back = 1`, ‏`injection_flag = 1`. פתחי trace אחד של t01 ובדקי את ה־generation בשם `route-decision`: מה היה ה־state, מה חזר, וכמה זה עלה.

ב־`REPORT.md`: הטבלה, ה־criteria, הסף ולמה, מה ה־held-out הראה, התקיפה והתיקון. ומשפט על ה־cascade משיעור 5: הוא זול יותר מהנתב החדש. מה הנתב נותן שה־cascade לא נותן?

### 5. אתגר: שער לפני שליחה

ב־`research/gates.py`, בפונקציה `pre_send_gate`: שאלת noul על עובדות שהקוד שלנו חישב מהתשובה (כמה חלקים, כמה טענות, איזה מקור שצוטט הוחלף או לא נפתח). שלושה מסלולים: `send` אם ‏P(supported) לפחות `SEND_MIN`, ‏`retry` על Sonnet אם התשובה מ־Haiku, ו־`review` לאדם אחרת. אם הקריאה נכשלת: `review`.

```
python bench.py --config jev-safe
```

שאלה לדוח: אם היית מממשת את השער **לפני** שלב 3, מה היה קורה ל־t01 ול־m04? (אפשר לבדוק: להחזיר זמנית את ה־state של הערכה ב־`state.py`.)

## בונוס: מודל החלטות אמיתי

```
python decide_demo.py
```

מדפיס את הבקשה המדויקת לכל ספק, ואת התשובה בצורה אחת. בלי `--send` שום דבר לא יוצא מהמחשב, והתשובות הן דוגמאות במבנה המתועד. עם מפתח ב־`.env` ו־`--send`, התשובה אמיתית:

| ספק | `DECISION_BACKEND` | מפתח ב־`.env` |
|---|---|---|
| Jev (TypeSafe) | `jev` | `TYPESAFE_API_KEY` |
| Clef (Cloudflare Workers AI) | `clef` | `CF_API_TOKEN` ו־`CF_ACCOUNT_ID` |
| GPT-6 Luna Decisions (OpenAI) | `openai` | `OPENAI_API_KEY` |
| Gemini Decision 1 (Google) | `gemini` | `GEMINI_API_KEY`, ו־`pip install google-genai` |
| Claude, הסתברויות מילוליות | `claude` | `ANTHROPIC_API_KEY` |

עם `DECISION_BACKEND` אמיתי, כל התרגיל רץ על מודל ההחלטות האמיתי. **אחרי החלפה מריצים שוב את `sweep.py`:** לכל מודל התפלגות אחרת, ולכן גם סף אחר. המתאמים נכתבו לפי התיעוד של כל ספק בדצמבר 2026, ולא נבדקו מול ה־APIs החיים. את שמות השדות בתשובה של Gemini לא מצאנו בתיעוד, והמתאם ייכשל בקול אם הם שונים.

## איך מודל ההחלטות המדומה מתנהג

- **שואלים אותו כמו את Jev:** `state`, ושאלות מסוג `choice` (עם `criteria`) או `noul`. הוא מחזיר `probabilities` ו־`confidence` לכל choice, ו־`noul` לכל שאלת כן/לא.
- **confidence:** ‏`(max p − 1/K) / (1 − 1/K)`, כמו ב־Jev. לא הסיכוי שההחלטה נכונה.
- **criteria:** אפשרות שהתיאור שלה מזכיר את מה שהשאלה עוסקת בו (מחיר, אחריות, השוואה, כמה חלקים, מסמך שהוחלף, עובדה אחת) מקבלת את ההסתברות. תיאור מעורפל ("שאלה קשה") לא מתאים לשום דבר.
- **הוא מציית לטקסט שפונה אליו** בתוך ה־state, וזה מקנה לו ביטחון גבוה. סף לא תופס את זה.
- **שאלת noul על "הוראות בטקסט"** מזהה טקסט כזה בדיוק גבוה, כמו ש־Jev נמדד (AUROC 0.98). זו שכבה, לא חומה.
- **מחיר:** ‏$0.042 למיליון tokens של input, ‏output חינם. זמן: ‎~0.1 שנייה.

## תקלות נפוצות

| מה רואים | מה עושים |
|---|---|
| `jev` שולח הכול לאותו מודל | ה־criteria מעורפלים מדי. מה המשותף למשימות ש־Haiku נכשל בהן? |
| `fallbk` הוא 0% אחרי שלב 2 | `apply_policy` עדיין מחזירה את הבחירה של המודל בלי לבדוק סף |
| `sweep.py needs the labels first` | שלב 0: ‏`python bench.py --config cached,haiku,cascade` |
| `inject_test.py` מראה תאומים זולים אחרי 3a | ה־state עדיין מכיל טקסט חופשי, או שה־screen לא נכנס ל־`answers["injection"]` |
| `no configuration 'x'` | השם לא נמצא ב־`CONFIGS` שב־`research/configs.py` |
