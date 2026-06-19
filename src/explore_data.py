import pandas as pd

def main():
    df = pd.read_csv("data/raw/cookie_cats.csv")

    print("=== Shape ===")
    print(df.shape)

    print("\n=== Columns and dtypes ===")
    print(df.dtypes)

    print("\n=== First 5 rows ===")
    print(df.head())

    print("\n=== Missing values ===")
    print(df.isnull().sum())

    print("\n=== Group sizes (version) ===")
    print(df["version"].value_counts())

    print("\n=== Retention_1 rate by version ===")
    print(df.groupby("version")["retention_1"].mean())

    print("\n=== Retention_7 rate by version ===")
    print(df.groupby("version")["retention_7"].mean())

    print("\n=== sum_gamerounds summary stats by version ===")
    print(df.groupby("version")["sum_gamerounds"].describe())

if __name__ == "__main__":
    main()
