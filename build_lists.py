"""Turn your Excel lists into the three plain text files the Python masker reads.

Run once, with your workbook next to this script (or pass its path):
    python build_lists.py Name_dictionary_allow_list_mine.xlsx

Reads sheet 'Name_Dictionary' (column A = first names, column B = last names; row 1 is a header)
and sheet 'Allow_list' (column A; row 1 is a header). Writes, one entry per line, in sheet order:
    first_names.txt   last_names.txt   allow_list.txt
Needs:  pip install openpyxl
These files are YOUR data. Check .gitignore before you commit anything.
"""
import os
import sys

try:
    import openpyxl
except ImportError:
    raise SystemExit("This script needs openpyxl. Run:  pip install openpyxl")

HERE = os.path.dirname(os.path.abspath(__file__))

# Monash-specific words you chose to drop from the allow list (never written to allow_list.txt)
DROP_FROM_ALLOW = set("""monash connect currents futures course advice semester graduations graduation eligibility
international visa coe enrolment re-enrolment application seas vtac ielts wam faculty conversion progression
student advisor caller support master bachelor diploma certificate australia melbourne clayton caulfield
peninsula parkville uk usi csp jd ocr vm""".split())


def sheet(wb, name):
    for ws in wb.worksheets:                       # sheet names are matched ignoring upper/lower case
        if ws.title.lower() == name.lower():
            return ws
    raise SystemExit("No sheet called %r. Sheets found: %s" % (name, [w.title for w in wb.worksheets]))


def column(ws, index):
    values = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        v = row[index] if len(row) > index else None
        v = "" if v is None else str(v).strip()
        if v:
            values.append(v)
    return values


def main(path):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    names, allow = sheet(wb, "Name_Dictionary"), sheet(wb, "Allow_list")
    allow_items = [a for a in column(allow, 0) if a.lower() not in DROP_FROM_ALLOW]
    out = {"first_names.txt": column(names, 0), "last_names.txt": column(names, 1),
           "allow_list.txt": allow_items}
    for filename, items in out.items():
        with open(os.path.join(HERE, filename), "w", encoding="utf-8") as f:
            f.write("\n".join(items) + "\n")
        print("wrote %-16s %7d entries" % (filename, len(items)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Name_dictionary_allow_list_mine.xlsx"))