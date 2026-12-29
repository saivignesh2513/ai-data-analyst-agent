"""Free tests for privacy.py (no AI, no network). All data is fake. Run: python test_privacy.py"""
import numpy as np
import pandas as pd
import privacy


def fake():
    return pd.DataFrame({
        "row": [1, 2, 3, 4],
        "customer_name": ["Alicia Marlowe", "Brent Okafor", "Alicia Marlowe", None],
        "email": ["alicia.marlowe@example.com", "b.okafor@example.org", "alicia.marlowe@example.com", "x@example.net"],
        "mobile": [412345678, 498765432, 412345678, 411000222],
        "product": ["Jordan Running Shoes", "Victoria Bitter 24 Pack", "Jordan Running Shoes", "Gift Card"],
        "order_value": [120.5, 33.0, 120.5, 9.99],
        "notes": ["born 22 August 1964, call back", "ok", "Delivery left with Brent Okafor", "none"],
    })


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    return ok


def main():
    df, original = fake(), fake()
    cols = ["customer_name", "email", "mobile", "notes"]
    s = privacy.sanitise(df, cols)
    res = []
    res.append(check("input frame is not changed", df.equals(original)))
    res.append(check("unpicked columns are identical", s.df[["row", "product", "order_value"]].equals(df[["row", "product", "order_value"]])))
    res.append(check("look-alike products survive in unpicked columns", s.df["product"].tolist() == df["product"].tolist()))
    masked_text = " ".join(s.df[c].astype(str).str.cat(sep=" ") for c in cols)
    leaks = [v for v in ["Alicia", "Marlowe", "Okafor", "alicia.marlowe", "412345678", "498765432", "22 August 1964"] if v in masked_text]
    res.append(check("no original personal value left in picked columns " + str(leaks), not leaks))
    res.append(check("the same name gets the same token", s.df["customer_name"][0] == s.df["customer_name"][2]))
    res.append(check("a missing value stays missing", pd.isna(s.df["customer_name"][3])))
    res.append(check("a name inside a note uses the same token as the name column", s.df["notes"][2].count(s.df["customer_name"][1]) == 1))
    res.append(check("counts by type add up", s.items["NAME"] > 0 and s.items["EMAIL"] == 4 and s.items["PHONE"] + s.items["IDNUM"] == 4 and s.items["DOB"] == 1 and s.total_items == sum(s.items.values())))
    res.append(check("distinct values replaced is reported", s.unique_values == len(s.masker.reverse_map) and s.unique_values > 0))
    q = s.mask_question("What did Alicia Marlowe spend?")
    res.append(check("a typed name in a question becomes the data's token", s.df["customer_name"][0] in q and "Alicia" not in q))
    answer = "Customer %s spent 120.50." % s.df["customer_name"][0]
    res.append(check("restore puts the real name back for display", s.restore(answer) == "Customer Alicia Marlowe spent 120.50."))
    res.append(check("restore leaves unknown tokens alone", s.restore("[NAME_9999]") == "[NAME_9999]"))
    res.append(check("suggested columns are hints only", privacy.suggest_columns(df) == ["customer_name", "email", "mobile", "notes"] or set(privacy.suggest_columns(df)) >= {"customer_name", "email", "notes"}))
    res.append(check("nothing is picked for the user", "customer_name" not in privacy.sanitise(df, []).columns))
    res.append(check("an empty pick masks nothing", privacy.sanitise(df, []).df.equals(df)))
    res.append(check("an unknown column name is ignored", privacy.sanitise(df, ["nope"]).columns == []))
    print("ALL PASS" if all(res) else "SOME FAILED")
    raise SystemExit(0 if all(res) else 1)


main()