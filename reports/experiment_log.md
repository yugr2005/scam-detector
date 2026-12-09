# Experiment Log

Every attempt we made, what happened, and what we decided. Newest at the bottom.

| Date | What we tried | What happened | What we did next |
|---|---|---|---|
| Nov 7 | Quick test: spam filter trained on 2012 UCI data, tested on modern IMC scams (uncleaned data) | Naive Bayes caught only ~6% of modern scams, LogReg ~71% | This became our main project question |
| Nov 7 | Trained a model on modern scams vs 2012 legit texts | 96% accuracy, but it flagged all 4 real bank/delivery texts we tried as scams (it learned "modern style = scam") | Decided we need a test set of realistic legit alerts to measure false alarms |
| Nov 7 | Checked the "LLM-generated" 10,191 SMS dataset as our AI-scam test set | Most messages were synonym-swapped copies of old UCI texts, not realistic AI scams | Rejected it |
| Nov 7 | Checked the Mishra & Soni 2022 smishing dataset | ~85% of its messages were copied from UCI | Dropped it to avoid duplicates between datasets |
| Nov 8 | Plan A: use Gemini to rewrite real scams to sound more convincing (AI-written scam test) | Gemini refused ("cannot generate or refine phishing or scam communications") | Switched to a disguise attack we build in our own code (look-alike characters) |
| Nov 8 | First disguise attack: random look-alike swaps in random words | No effect at all (98% caught before and after) | Changed it to target the words that matter most (scam trigger words) |
| Nov 8 | Targeted disguise attack (top scam words) | LogReg dropped 98% -> 88%; a cleanup step that undoes look-alikes brought it back to 98% | Kept this as one of our stress tests |
| Dec 6 | Looked at IMC text format before cleaning | Found ~20 kinds of privacy tags (<URL>, <DATE_TIME>, <NAMED_ENTITY>...) that UCI doesn't have; a model could learn "has a tag = scam" | Built regex masking so links/phones/emails/numbers look the same in both datasets, and removed tags UCI can't match |
| Dec 6 | Removed duplicates, then masked | ~500 more scams became identical after masking (same scam, different link) | Removed duplicates again after masking: final 20,570 messages |
| Dec 6 | Generated legit alerts with gemini-3.8-flash | 503 "overloaded" errors for days | Wrote check_gemini.py to test all models, added a fallback model list; all 200 alerts came from gemini-3.5-flash-lite |
| Dec 6 | Manually read all 200 generated legit alerts | 1 described a known scam pattern (Zelle "log in to accept"); ~4 others look very scam-like but are realistic | Removed the Zelle one (199 left), kept the rest as hard test cases |
| Dec 6 | EDA on training set | Old spam = prizes + phone numbers; modern scams = accounts + links; legit 2012 texts almost never have links/account words; strong India skew (SBI, rs, PAN) | Predicted our models will false-alarm on real legit alerts; scam-type classifier will use only 4 clear types |
| Dec 6 | Old filter (trained on 2012 only) on modern data | NB: 70% -> 5.9% recall. LogReg: 94% -> 62% recall, BUT flags 81% of legit alerts | Showed that "62% caught" was misleading; next we train on modern data |