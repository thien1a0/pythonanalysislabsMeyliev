"""Форматы хранения данных: CSV, JSON, Parquet, HDF5."""
from pathlib import Path
import json
import time
import pandas as pd


def run():
    out = Path("outputs"); out.mkdir(exist_ok=True)
    df = pd.DataFrame({"id":[1,2,3,4], "name":["Ann","Bob","Cara","Dan"], "age":[25,31,28,40],
        "salary":[50000.,62000.,58000.,72000.], "department":["IT","HR","IT","Sales"],
        "hiredate":pd.to_datetime(["2020-01-01","2019-03-04","2021-06-07","2018-02-02"]),
        "is_active":[True,True,False,True]})
    df.to_csv(out/"employees_index.csv")
    df.to_csv(out/"employees.csv", index=False)
    print("CSV sizes", (out/"employees_index.csv").stat().st_size, (out/"employees.csv").stat().st_size)
    print(pd.read_csv(out/"employees.csv", parse_dates=["hiredate"], usecols=["id","name","hiredate"]).dtypes)
    nested = pd.DataFrame({"id":[1,2], "name":["Ann","Bob"], "skills":[["Python","SQL"],["Excel"]]})
    for orient in ("records","columns","index","split"):
        nested.to_json(out/f"employees_{orient}.json", orient=orient, force_ascii=False)
    print("normalized:", pd.json_normalize(json.loads((out/"employees_records.json").read_text(encoding="utf-8"))))
    for compression in ("snappy","gzip","brotli"):
        df.to_parquet(out/f"employees_{compression}.parquet", compression=compression, index=False)
    print("Parquet selective:", pd.read_parquet(out/"employees_snappy.parquet", columns=["name","salary"]))
    try:
        for key, frame in (("employees",df),("department_summary",df.groupby("department").salary.mean().reset_index())):
            frame.to_hdf(out/"employees.h5", key=key, mode="w" if key=="employees" else "a", format="table")
        print("HDF5 query:", pd.read_hdf(out/"employees.h5", "employees", where="salary > 55000"))
    except ImportError:
        print("Install tables to run the HDF5 part.")
    metrics=[]
    for fmt in ("csv","parquet"):
        path={"csv":out/"employees.csv","parquet":out/"employees_snappy.parquet","hdf":out/"employees.h5"}[fmt]
        t=time.perf_counter()
        if fmt=="csv": df.to_csv(path,index=False); pd.read_csv(path)
        elif fmt=="parquet": df.to_parquet(path,index=False); pd.read_parquet(path)
        metrics.append({"format":fmt,"size_bytes":path.stat().st_size,"write_read_seconds":time.perf_counter()-t})
    try:
        path=out/"employees.h5"; t=time.perf_counter()
        df.to_hdf(path,key="data",mode="w"); pd.read_hdf(path,"data")
        metrics.append({"format":"hdf","size_bytes":path.stat().st_size,"write_read_seconds":time.perf_counter()-t})
    except ImportError:
        pass
    report=pd.DataFrame(metrics); report.to_csv(out/"format_report.csv",index=False); print(report)


if __name__ == "__main__":
    run()
