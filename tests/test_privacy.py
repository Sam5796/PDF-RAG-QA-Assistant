from src import privacy

texts = [
    "Dana from Lakeside, 555-0141, dana@example.com, says her insulin arrived warm.",
    "Customer at (714) 555-0188 wants a refund for RA-55102.",
    "Is HR-99103-02 frozen? And what is NDC 68012-003-16?",
    "Delivery DLV-20417 came on 2026-12-10.",
]

for text in texts:
    print(privacy.hide_personal_data(text))