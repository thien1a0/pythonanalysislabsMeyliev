"""SQLite, SQLAlchemy, параметры, chunking, bulk insert, DuckDB и ETL."""
from pathlib import Path
import sqlite3
import time
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text


def run():
    out=Path("outputs"); out.mkdir(exist_ok=True)
    # Task 1: load the supplied SQL statements into a local test database.
    sql_text=Path(__file__).with_name("SQL.txt").read_text(encoding="utf-8")
    test_db=out/"test.db"
    if test_db.exists():
        test_db.unlink()
    with sqlite3.connect(test_db) as con:
        con.executescript(sql_text)
        print("SQLite version:",con.execute("select sqlite_version()").fetchone()[0])
        con.execute("update Teacher set Experience = cast(strftime('%Y','now') as integer)-cast(substr(Joining_Date,1,4) as integer)")
        for row in con.execute("""select s.School_Id,s.School_Name,s.Place_Count,t.Teacher_Id,
            t.Teacher_Name,t.Joining_Date,t.Speciality,t.Salary,t.Experience
            from Teacher t join School s using(School_Id) order by t.Teacher_Id"""):
            print("School:",row[:3],"Teacher:",row[3:])
    # Task 2: append three students and connect them to their cars.
    students_db=out/"Students.db"
    if students_db.exists():
        students_db.unlink()
    import shutil
    shutil.copy2(Path(__file__).with_name("Students.db"),students_db)
    with sqlite3.connect(students_db) as con:
        new_students=pd.DataFrame({"Student_id":[101,102,103],"Student_name":["Alex","Maria","Ivan"],
                                   "School_id":[1,1,2]})
        new_students.to_sql("Students",con,if_exists="append",index=False)
        cars=pd.DataFrame({"Car":["Toyota","Kia","BMW"],"Student_Id":[101,102,103]})
        cars.to_sql("Cars",con,if_exists="replace",index=False)
        joined=pd.read_sql_query("""select Students.Student_name, Cars.Car from Students
            join Cars on Students.Student_id=Cars.Student_Id""",con)
        joined.to_excel(out/"task2.xlsx",index=False)
        print("Students and Cars:",joined)
    source=pd.DataFrame({"id":range(1,101),"name":[f"Employee {i}" for i in range(1,101)],
      "department":np.random.default_rng(42).choice(["IT","HR","Sales"],100),
      "salary":np.random.default_rng(4).integers(40000,120000,100),
      "hire_date":pd.date_range("2020-01-01",periods=100).astype(str)})
    engine=create_engine("sqlite:///outputs/lab.db")
    source.to_sql("employees",engine,if_exists="replace",index=False)
    print("SELECT table:", pd.read_sql_table("employees",engine).head())
    print("SELECT query:", pd.read_sql_query("select * from employees limit 3",engine))
    with engine.begin() as conn:
        filtered=pd.read_sql_query(text("select * from employees where salary >= :minimum").bindparams(minimum=80000),conn)
        print("parameterized:",filtered.head())
        conn.exec_driver_sql("create index if not exists idx_employee_department on employees(department)")
    t=time.perf_counter(); full=pd.read_sql_table("employees",engine); pandas_filtered=full[full.salary>=80000]
    print("Pandas filter",time.perf_counter()-t,"bytes",int(full.memory_usage(deep=True).sum()))
    t=time.perf_counter(); sql_filtered=pd.read_sql_query("select * from employees where salary>=80000",engine)
    print("SQL filter",time.perf_counter()-t,"bytes",int(sql_filtered.memory_usage(deep=True).sum()))

    events=pd.DataFrame({"event_id":np.arange(200000),"grp":np.arange(200000)%20,"value":np.arange(200000)%101})
    events.to_sql("events",engine,index=False,if_exists="replace",chunksize=10000,method="multi")
    whole=pd.read_sql_query("select * from events",engine)
    chunk_result=pd.concat([g.groupby("grp").value.sum() for g in pd.read_sql_query("select * from events",engine,chunksize=10000)]).groupby(level=0).sum()
    sql_result=pd.read_sql_query("select grp, sum(value) total from events group by grp",engine).set_index("grp").total
    print("Chunk vs SQL equals:",np.allclose(chunk_result.sort_index(),sql_result.sort_index()),"all rows",len(whole))
    sample=pd.DataFrame({"v":np.arange(200000)})
    for method in (None,"multi"):
        t=time.perf_counter(); sample.to_sql("bench",engine,index=False,if_exists="replace",method=method,chunksize=5000)
        print("to_sql",method,time.perf_counter()-t)
    with sqlite3.connect(out/"lab.db") as con:
        t=time.perf_counter(); con.executemany("insert into bench(v) values (?)",((int(x),) for x in range(200000)))
        print("executemany",time.perf_counter()-t)
    with engine.begin() as conn:
        conn.exec_driver_sql("create table if not exists employee_schema (id integer primary key, name text not null, department text not null, salary real not null)")
        conn.exec_driver_sql("create index if not exists idx_department on employee_schema(department)")
    print("Index query:",pd.read_sql_query("select department,avg(salary) from employees group by department",engine))
    try:
        import duckdb
        parquet=out/"events.parquet"; events.to_parquet(parquet,index=False)
        print("DuckDB Parquet:",duckdb.query(f"select grp, avg(value) from read_parquet('{parquet.as_posix()}') group by grp").df())
    except ImportError:
        print("DuckDB not installed; install duckdb for lab 8.")
    source["salary_category"]=pd.cut(source.salary,[-np.inf,60000,90000,np.inf],labels=["low","medium","high"])
    source["tenure_days"]=(pd.Timestamp.today()-pd.to_datetime(source.hire_date)).dt.days
    source.to_sql("employee_report",engine,index=False,if_exists="replace")
    print("ETL:",pd.read_sql_query("select department,count(*) n,avg(salary) avg_salary from employee_report group by department",engine))


if __name__=="__main__": run()
