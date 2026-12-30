"""Free tests for privacy.py (no AI, no network). All data is fake. Run: python test_privacy.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    # charts: restored on a copy, the stored chart stays masked
    tokens = list(s.df["customer_name"].dropna())
    for kind in ("bar", "barh"):
        fig, ax = plt.subplots()
        getattr(ax, kind)(tokens[:2], [3, 5])
        ax.set_title("Revenue for " + tokens[0])
        ax.legend(["Series " + tokens[1]])
        fig.canvas.draw()
        clone = privacy.restore_figure(fig, s.restore)
        clone.canvas.draw()
        cax, oax = clone.axes[0], fig.axes[0]
        ticks = [x.get_text() for x in (cax.get_xticklabels() if kind == "bar" else cax.get_yticklabels())]
        old = [x.get_text() for x in (oax.get_xticklabels() if kind == "bar" else oax.get_yticklabels())]
        res.append(check(kind + " chart: category labels, title and legend show the real names on the copy",
                         ticks == ["Alicia Marlowe", "Brent Okafor"] and "Alicia Marlowe" in cax.get_title()
                         and "Brent Okafor" in cax.get_legend().get_texts()[0].get_text()))
        res.append(check(kind + " chart: the stored chart stays masked", old == tokens[:2] and "[NAME_" in oax.get_title()))
        plt.close("all")
    # markdown: a token at the start of a list item must survive being rendered
    esc = privacy.escape_tokens("- 1. [NAME_0067]: 7,190.16\n\nTop is [NAME_0143], mail [EMAIL_0001] [DOB_0002] [X_1]")
    res.append(check("escape_tokens escapes brackets and underscores of real tokens only",
                     "\\[NAME\\_0067\\]: 7,190.16" in esc and "\\[EMAIL\\_0001\\]" in esc and "[X_1]" in esc))
    try:
        from markdown_it import MarkdownIt
        md = MarkdownIt()
        raw, fixed = md.render("- 1. [NAME_0067]: 7,190.16"), md.render(privacy.escape_tokens("- 1. [NAME_0067]: 7,190.16"))
        res.append(check("without escaping the line vanishes in Markdown; with it the token shows", "NAME_0067" not in raw and "[NAME_0067]: 7,190.16" in fixed))
    except ImportError:
        print("SKIP markdown rendering check (markdown_it not installed)")
    # question masking is conservative: known values only
    qdf = pd.DataFrame({"customer_name": ["Alicia Marlowe", "Brent Okafor"], "notes": ["Jordan was rude", "ok"],
                        "product": ["Jordan Running Shoes", "Standing Desk"], "region": ["North America", "Europe"]})
    qs = privacy.sanitise(qdf, ["customer_name", "notes"])
    code = qs.df["customer_name"][0]
    q1 = qs.mask_question("Revenue for Standing Desk in North America, orders above 100000 or 3987.91, for alicia marlowe?")
    res.append(check("question masking replaces a known name (any case) with its code", code in q1 and "alicia" not in q1.lower()))
    res.append(check("question masking leaves products, regions and numbers exactly as typed",
                     "Standing Desk in North America" in q1 and "100000" in q1 and "3987.91" in q1))
    res.append(check("a single word that also sits in an unmasked column is left alone (Jordan Running Shoes)",
                     "Jordan Running Shoes" in qs.mask_question("Sales of Jordan Running Shoes?")))
    # ---- trust numbers --------------------------------------------------------------------------------------
    import types

    class FakeAnalyzer:
        """Stands in for Presidio: flags the word 'Gift' as a person and 'April' or 'April 2024' as a date."""
        def analyze(self, text, language, entities):
            out = []
            for word, kind in (("Gift", "PERSON"), ("April 2024", "DATE_TIME"), ("April", "DATE_TIME")):
                i = text.find(word)
                if i >= 0 and not any(o.start <= i < o.end for o in out):
                    out.append(types.SimpleNamespace(entity_type=kind, start=i, end=i + len(word), score=0.85))
            return out

    cdf = pd.DataFrame({"name": ["Alicia Marlowe", "Brent Okafor"], "notes": ["Gift for April", "call back April 2024 re Gift"]})
    cs = privacy.sanitise(cdf, ["name", "notes"])
    cov = privacy.coverage_estimate(cs, analyzer=FakeAnalyzer())
    res.append(check("coverage counts tokens as masked and Presidio findings as leftovers (a bare month name is ignored)",
                     cov["masked"] == 2 and cov["leftovers"] == 3 and abs(cov["coverage"] - 0.4) < 1e-9 and not cov["sampled"]))
    res.append(check("coverage reports where the leftovers are", ("notes", "Gift") in cov["examples"]))
    big = pd.DataFrame({"name": ["Person %d Smith" % i for i in range(30)]})
    cb = privacy.coverage_estimate(privacy.sanitise(big, ["name"]), max_cells=10, analyzer=FakeAnalyzer())
    res.append(check("a large file is sampled and says so", cb["sampled"] and cb["checked"] == 10 and cb["distinct"] == 30))
    privacy._analyzer.cache_clear()
    orig = privacy._analyzer
    privacy._analyzer = lambda: None
    res.append(check("without Presidio the estimate is None, not a made-up number", privacy.coverage_estimate(cs) is None))
    privacy._analyzer = orig

    # leak check: exact
    masked_csv = s.df.to_csv(index=False)
    res.append(check("leak check: nothing found in the masked copy", privacy.leak_check(s, [masked_csv])["found"] == []))
    found = privacy.leak_check(s, [df.to_csv(index=False)])["found"]
    res.append(check("leak check: control, the original file is flagged", "Alicia Marlowe" in found and "alicia.marlowe@example.com" in found))
    inst = privacy.leak_check(s, ["Alicia Marlowe ordered. alicia marlowe called. Brent Okafor too."])
    res.append(check("leak check counts instances as well as distinct values", inst["found"] == ["Alicia Marlowe", "Brent Okafor"] and inst["instances"] == 3))
    wl = privacy.sanitise(pd.DataFrame({"n": ["Ann Lee"]}), ["n"])
    res.append(check("leak check matches whole words only (Ann is not found inside Joanne)",
                     privacy.leak_check(wl, ["Joanne Leeds ordered"])["found"] == []))
    res.append(check("leak check ignores case", "Ann Lee" in privacy.leak_check(wl, ["ANN LEE ordered"])["found"]))

    sample_text = "Customer %s asked about %s and %s." % (s.df["customer_name"][0], s.df["customer_name"][1], s.df["customer_name"][0])
    used_tokens = privacy.tokens_used(s, [sample_text, "unknown [NAME_9999] code"])
    res.append(check("tokens_used lists the distinct masked codes the AI was given, ignoring unknown codes",
                     used_tokens == sorted({s.df["customer_name"][0], s.df["customer_name"][1]})))

    # the recording client keeps every piece of text that is really sent, including nested tool results
    class FakeReal:
        def __init__(self):
            self.messages = self
            self.calls = 0
        def create(self, **kw):
            self.calls += 1
            return "reply"
    fr = FakeReal()
    rc = privacy.RecordingClient(fr)
    block = types.SimpleNamespace(type="tool_result", content=[{"type": "text", "text": "Alicia Marlowe spent 5"}])
    out = rc.messages.create(model="m", messages=[{"role": "user", "content": "hello"}, {"role": "user", "content": [block]}])
    res.append(check("the recording client passes the call through and records nested text",
                     out == "reply" and fr.calls == 1 and "hello" in rc.sent[0] and "Alicia Marlowe spent 5" in rc.sent[0]))
    print("ALL PASS" if all(res) else "SOME FAILED")
    raise SystemExit(0 if all(res) else 1)


main()