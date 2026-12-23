"""Основы Pandas и обработка заказов (темы 2 и 2.1)."""
from pathlib import Path
import numpy as np
import pandas as pd


def run():
    data = {
        "name": ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry"],
        "department": ["IT", "HR", "IT", "Finance", "HR", "IT", "Finance", "HR"],
        "salary": [80000, 60000, 90000, 75000, np.nan, 85000, 70000, 62000],
        "bonus": [5000, 3000, np.nan, 4000, 2000, 6000, 3500, np.nan],
        "hire_date": pd.to_datetime(["2020-01-15", "2019-03-22", "2021-07-01", "2018-11-05",
                                     "2022-02-10", "2020-09-30", "2019-12-12", "2021-05-20"])
    }
    df = pd.DataFrame(data)
    print("1", df.head(), df.tail(), df.dtypes, df.describe(include="all"))
    print("2 IT:", df.loc[df.department == "IT", ["name", "salary"]])
    print(df.iloc[:3, :2], df[df.salary > 70000])
    df["total_comp"] = df.salary.fillna(0) + df.bonus.fillna(0)
    print("3 missing:", df.isna().sum())
    df["salary"] = df.salary.fillna(df.groupby("department").salary.transform("mean"))
    df["bonus"] = df.bonus.fillna(0)
    print("4 aggregate:", df.groupby("department").agg(avg_salary=("salary", "mean"),
          max_bonus=("bonus", "max"), employees=("name", "count")).sort_values("avg_salary", ascending=False))
    managers = pd.DataFrame({"department": ["IT", "HR", "Finance"], "manager": ["Alex", "Sam", "Lee"]})
    print("5 join:", df.merge(managers, on="department", how="left"))
    df = pd.concat([df, pd.DataFrame([{"name":"Ivy","department":"IT","salary":71000,
        "bonus":1000,"hire_date":pd.Timestamp("2024-01-01"),"total_comp":72000}])], ignore_index=True)
    print("6 top compensation:", df.nlargest(3, "total_comp"))

    # Lab 2.1: complete order workflow on reproducible data when source CSV is absent.
    orders = pd.read_csv(Path(__file__).with_name("orders.csv"))
    orders["client_clean"] = orders.client.str.strip().str.title()
    orders["city_clean"] = orders.city.str.strip().str.title()
    orders["category_clean"] = orders.category.str.strip().str.lower()
    orders["product_clean"] = orders["product"].str.strip().str.upper()
    orders["revenue"] = (orders.qty * orders.price * (1-orders.discount)).round(2)
    orders["revenue_rank"] = orders.revenue.rank(method="dense", ascending=False).astype(int)
    orders["order_date"] = pd.to_datetime(orders.order_date)
    orders = orders.sort_values(["revenue", "order_date"], ascending=[False, True])
    orders["order_year"] = orders.order_date.dt.year
    orders["order_month"] = orders.order_date.dt.month
    orders["order_quarter"] = orders.order_date.dt.quarter
    orders["order_weekday"] = orders.order_date.dt.day_name()
    orders["is_weekend"] = orders.order_date.dt.day_of_week >= 5
    orders["delivery_date"] = orders.order_date + pd.to_timedelta(orders.delivery_days, unit="D")
    orders["days_to_month_end"] = orders.order_date.dt.days_in_month - orders.order_date.dt.day
    keys = ["client_clean", "order_date", "product_clean"]
    orders["duplicate_group_flag"] = orders.duplicated(keys, keep=False)
    orders = orders.sort_values("revenue", ascending=False).drop_duplicates(keys).sort_values("order_id")
    orders["revenue_segment"] = pd.cut(orders.revenue, [0,1000,5000,20000,float("inf")],
        labels=["low","medium","high","vip"], right=False)
    orders["status_ru"] = orders.status.map({"new":"новый","paid":"оплачен","shipped":"отправлен",
        "cancelled":"отменён","returned":"возврат"})
    orders["promo_used"] = orders.promo_code.ne("NO_PROMO")
    orders["priority"] = np.select([orders.status.isin(["cancelled","returned"]),
        (orders.revenue >= 20000)&(orders.delivery_days <= 3), orders.revenue >= 5000],
        ["archive","A","B"], default="C")
    orders["manager_email"] = orders.manager.str.lower().str.strip().str.replace(r"\s+", ".", regex=True)+"@shop.ru"
    orders["final_comment"] = orders.client_clean + ": " + orders.priority + ", " + orders.revenue_segment.astype(str)
    out = Path("outputs"); out.mkdir(exist_ok=True)
    orders.to_csv(out/"orders_final.csv", index=False)
    print("12 saved outputs/orders_final.csv")


if __name__ == "__main__":
    run()
