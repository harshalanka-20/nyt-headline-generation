"""Read-only chronological preprocessing audit based on the original analysis notebook."""
import argparse
import ast
from pathlib import Path
import pandas as pd

# Document the implemented preprocessing rules. This does NOT rewrite source split CSVs.
def parse_nyt_keywords(value):
    if pd.isna(value):
        return ''
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple)):
                return ', '.join(str(item).strip() for item in parsed if str(item).strip())
        except (ValueError, SyntaxError, TypeError):
            pass
        return value.strip()
    return str(value)

def prepare_raw_nyt(raw):
    df = raw.drop(columns=['Unnamed: 0'], errors='ignore').copy()
    df = df.dropna(subset=['ID','title','abstract','Date','topic'])
    for field in ('title', 'abstract'):
        df[field] = df[field].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    df = df[df.title.ne('') & df.abstract.ne('')]
    df['parsed_date'] = pd.to_datetime(df.Date, errors='coerce', utc=True)
    df = df.dropna(subset=['parsed_date']).sort_values(['parsed_date','ID'], kind='stable')
    df = df.drop_duplicates('ID', keep='first')
    df['year'] = df.parsed_date.dt.year
    df = df[df.year.between(2008, 2021)].copy()
    df['abstract_key'] = df.abstract.str.casefold().str.strip()
    df = df.drop_duplicates('abstract_key', keep='first')
    df['keywords_text'] = df.keywords.map(parse_nyt_keywords)
    return df[['ID','year','abstract','title','topic','keywords_text']]


def split_by_year(frame):
    return {
        'train': frame.loc[frame.year.between(2008, 2017)].copy(),
        'validation': frame.loc[frame.year.eq(2018)].copy(),
        'test': frame.loc[frame.year.between(2019, 2021)].copy(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True, help='Authorized local raw NYT CSV')
    args = parser.parse_args()
    raw = pd.read_csv(args.csv, dtype={'ID': str})
    clean = prepare_raw_nyt(raw)
    print(f'Raw: {len(raw):,} | Clean: {len(clean):,}')
    for name, part in split_by_year(clean).items():
        print(f'{name}: {len(part):,}')
    print('Read-only audit; no source data or split files written.')


if __name__ == '__main__':
    main()
