import pandas as pd
import sys

path = r"C:\Users\Sanja\Downloads\fer2013.csv\fer2013.csv"

def main():
    try:
        df = pd.read_csv(path)
        print("Loaded CSV shape:", df.shape)
        print("--- Head ---")
        print(df.head().to_string())
    except Exception as e:
        print("Error loading CSV:", e, file=sys.stderr)


if __name__ == "__main__":
    main()
