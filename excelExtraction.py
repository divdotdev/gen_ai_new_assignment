from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EXCEL_PATH = BASE_DIR / "sample pdf" / "student_marks_100.xlsx"


def load_excel_sheets(
    file_path: str | Path = DEFAULT_EXCEL_PATH,
) -> dict[str, pd.DataFrame]:
    """Read all sheets from an Excel workbook into a dictionary of DataFrames."""
    excel_path = Path(file_path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    return pd.read_excel(excel_path, sheet_name=None)


if __name__ == "__main__":
    workbook_sheets = load_excel_sheets()
    print("Available sheets:", list(workbook_sheets.keys()))
    for name, frame in workbook_sheets.items():
        print(f"\n--- Sheet: {name} ({frame.shape[0]} rows x {frame.shape[1]} cols) ---")
        print(frame.head())
