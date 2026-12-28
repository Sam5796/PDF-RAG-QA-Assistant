import re


# Replace personal details with labels before the text is sent anywhere
def hide_personal_data(text):
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", text)                  # name@site.com
    text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[ID NUMBER]", text)                # 123-45-6789
    text = re.sub(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b", "[PHONE]", text)      # 714-555-0188
    text = re.sub(r"\b\d{3}-\d{4}\b", "[PHONE]", text)                          # 555-0141
    return text