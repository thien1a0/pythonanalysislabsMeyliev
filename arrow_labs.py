"""Pandas Arrow, Parquet partitioning, Dask and Modin."""
from pathlib import Path
import string
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq


def run():
    out=Path("outputs"); out.mkdir(exist_ok=True)
    rng=np.random.default_rng(42)
    frame=pd.DataFrame({"id":range(100000),"category":rng.choice(list("ABCD"),100000),
        "description":[None if x<.15 else "".join(rng.choice(list(string.ascii_letters),20)) for x in rng.random(100000)],
        "value":rng.normal(size=100000)})
    frame.to_csv(out/"lab_data.csv",index=False)
    for backend in (None,"pyarrow"):
        df=pd.read_csv(out/"lab_data.csv",dtype_backend=backend) if backend else pd.read_csv(out/"lab_data.csv")
        print("CSV backend",backend,df.dtypes,df.memory_usage(deep=True).sum()/1024**2)
    table=pa.Table.from_pandas(df)
    print("Arrow schema/rows",table.schema,table.num_rows)
    filtered=table.filter(pc.and_(pc.greater(table["value"],0),pc.not_equal(table["category"],"D")))
    result=filtered.to_pandas(types_mapper=pd.ArrowDtype)
    print("Arrow means",result.groupby("category",observed=True).value.mean(),result.dtypes)

    n=300000
    sales=pd.DataFrame({"order_id":np.arange(n),"region":rng.choice(["North","South","West","East"],n),
        "order_date":pd.Timestamp("2023-01-01")+pd.to_timedelta(rng.integers(0,730,n),unit="D"),
        "amount":rng.random(n)*1000,"customer":[f"cust_{i}" for i in rng.integers(0,50000,n)]})
    sales["year"]=sales.order_date.dt.year
    root=out/"sales_parquet"
    pq.write_to_dataset(pa.Table.from_pandas(sales,preserve_index=False),root_path=str(root),partition_cols=["region","year"])
    pfilter=pd.read_parquet(root,filters=[("region","==","North"),("amount",">",500)])
    dataset=ds.dataset(root,format="parquet",partitioning="hive")
    fragments=list(dataset.get_fragments()); selection=dataset.to_table(filter=(ds.field("region")=="North")&(ds.field("amount")>500))
    print("Dataset fragments before/after region",len(fragments),len(list(dataset.get_fragments(filter=ds.field("region")=="North"))))
    arrow_result=selection.to_pandas(types_mapper=pd.ArrowDtype)
    print("filtered counts",len(pfilter),len(arrow_result))

    big=pd.DataFrame({"category":rng.choice(list("ABCD"),5_000_000),"value":rng.random(5_000_000)})
    path=out/"large.parquet"; big.to_parquet(path,index=False)
    t=time.perf_counter(); pd_result=big[big.value>.5].groupby("category").value.mean()
    print("pandas seconds",time.perf_counter()-t,pd_result)
    try:
        import dask.dataframe as dd
        t=time.perf_counter(); ddf=dd.read_parquet(path); lazy=ddf[ddf.value>.5].groupby("category").value.mean()
        print("Dask partitions",ddf.npartitions,"Dask result",lazy.compute(),"seconds",time.perf_counter()-t)
    except ImportError: print("Install dask[dataframe] to run Dask section.")
    try:
        import modin.pandas as mpd
        t=time.perf_counter(); mdf=mpd.read_parquet(path); print("Modin result",mdf[mdf.value>.5].groupby("category").value.mean(),"seconds",time.perf_counter()-t)
    except Exception as exc: print("Modin unavailable:",exc)
    arrow_df=pd.read_parquet(path,dtype_backend="pyarrow")
    print("Arrow backed:",arrow_df.dtypes)


if __name__=="__main__": run()
