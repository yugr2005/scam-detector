# runs mask_text on a few example messages so we can check the regex by eye
# run from the main project folder: python src/test_masking.py

from clean_data import mask_text

examples = [
    "USPS: Your package <NAMED_ENTITY> could not be delivered on <DATE_TIME>. Update here: <URL>",
    "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 08452810075over18's",
    "Call 0871-872-9758 now or visit www.getzed.co.uk for your prize",
    "Email me at john.smith@gmail.com when you get home",
    "Your card <US_BANK_NUMBER> was charged $500.00, if not you click http://bit.ly/abc123",
    "Dear SBI user, update your PAN card at sbi-kyc.com/login or call <PHONE_NUMBER>",
    "Does not operate after  &lt;#&gt;  or what, see &lt;URL&gt; &amp; call me",
]

for msg in examples:
    print("BEFORE:", msg)
    print("AFTER: ", mask_text(msg))
    print()