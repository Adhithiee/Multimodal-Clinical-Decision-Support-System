import re
import pandas as pd

def clean_redacted_text(text):
    if not isinstance(text, str) or pd.isna(text):
        return ""

    text = re.sub(r'\bXXXX\s*-\s*year\s*-\s*old\b', '[Age]-year-old', text, flags=re.IGNORECASE)
    text = re.sub(r'\bXXXX\s+year\s+old\b', '[Age]-year-old', text, flags=re.IGNORECASE)
    text = re.sub(r'\bXXXX\s*-year-old\b', '[Age]-year-old', text, flags=re.IGNORECASE)

    text = re.sub(r'\b(dated|date of|on|from)\s+XXXX\b', r'\1 [Date]', text, flags=re.IGNORECASE)

    text = re.sub(r'\b(at|around)\s+XXXX\s+(hours|hrs)\b', r'\1 [Time]', text, flags=re.IGNORECASE)

    text = re.sub(r'\bXXXX\b', '', text)

    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\s+([.,;?])', r'\1', text)
    text = re.sub(r',+', ',', text)
    text = re.sub(r'\s*,+\s*\.', '.', text)

    return text.strip()

def preprocess_reports_df(reports_path):
    df = pd.read_csv(reports_path)
    df.columns = [col.lower() for col in df.columns]

    for col in ['findings', 'impression', 'indication']:
        if col in df.columns:
            df[col] = df[col].apply(clean_redacted_text)

    df = df.fillna("")
    return df
