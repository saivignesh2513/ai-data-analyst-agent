import pandas as pd
import tools as T

df = pd.read_csv("data/sales_data.csv")
print(len(T.TOOLS), "tools")
print(T.get_total(df, "revenue"))
print(T.average_of(df, "revenue"))
print(T.count_rows(df, "region", "West"), T.count_rows(df, "discount_pct", "10"))
print(T.total_by(df, "region", "revenue"))
print(T.revenue_by_month(df, "order_date", "revenue").loc["2026-09"])
print(T.get_ratio(df, "revenue", "quantity", "region"))
print(T.group_summary(df, "region", "nunique", "customer_id"))
print(T.top_rows(df, "revenue", 1, ascending=True))
print(T.list_values(df, "region"))
print(T.make_chart(df, "bar", "region", "revenue").splitlines()[0], len(T.figures))
print(T.make_chart(df, "line", "order_date", "revenue").splitlines()[0], len(T.figures))
print(T.make_chart(df, "bar", "category", agg="count").splitlines()[0], len(T.figures))
print(T.describe_data(df).splitlines()[:2])
