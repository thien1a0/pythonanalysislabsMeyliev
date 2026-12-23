"""Графики Matplotlib, Seaborn, Plotly и Bokeh."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def run():
    out=Path("outputs"); out.mkdir(exist_ok=True)
    rng=np.random.default_rng(42); n=300
    df=pd.DataFrame({"date":pd.date_range("2025-01-01",periods=n),"region":rng.choice(["North","South","East"],n),
        "users":rng.integers(100,3000,n),"revenue":rng.normal(5000,1300,n).clip(0),
        "conversion":rng.random(n)*.15})
    fig,ax=plt.subplots(2,2,figsize=(10,7))
    ax[0,0].hist(df.revenue,bins=20); ax[0,0].set_title("Revenue distribution")
    df.groupby("region").users.mean().plot.bar(ax=ax[0,1],title="Users by region")
    ax[1,0].scatter(df.users,df.revenue,alpha=.5); ax[1,0].set_title("Users vs revenue")
    df.set_index("date").revenue.rolling(14).mean().plot(ax=ax[1,1],title="14-day revenue")
    fig.tight_layout(); fig.savefig(out/"matplotlib.png"); plt.close(fig)
    sns.pairplot(df[["users","revenue","conversion","region"]],hue="region"); plt.savefig(out/"pairplot.png"); plt.close("all")
    corr=df[["users","revenue","conversion"]].corr(method="spearman")
    sns.heatmap(corr,annot=True); plt.savefig(out/"correlation.png"); plt.close("all")
    sns.jointplot(data=df,x="users",y="revenue",kind="reg"); plt.savefig(out/"jointplot.png"); plt.close("all")
    sns.histplot(data=df,x="conversion",hue="region",kde=True); plt.savefig(out/"conversion_by_region.png"); plt.close("all")
    sns.boxplot(data=df,x="region",y="revenue",hue="region"); plt.savefig(out/"revenue_boxplot.png"); plt.close("all")
    sns.violinplot(data=df,x="region",y="conversion"); plt.savefig(out/"conversion_violin.png"); plt.close("all")
    # Matplotlib dual axis, max annotation and vector/raster outputs.
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,ax=plt.subplots()
    ax.plot(df.date,df.revenue,color="tab:blue",label="Revenue")
    ax2=ax.twinx(); ax2.plot(df.date,df.users,color="tab:orange",label="Users")
    peak=df.revenue.idxmax()
    ax.annotate(f"max={df.revenue.iloc[peak]:.0f}",xy=(df.date.iloc[peak],df.revenue.iloc[peak]),
                xytext=(10,15),textcoords="offset points",arrowprops={"arrowstyle":"->"})
    fig.tight_layout(); fig.savefig(out/"dual_axis.png",dpi=150); fig.savefig(out/"dual_axis.svg",dpi=150); plt.close(fig)
    try:
        import plotly.express as px
        px.scatter(df,x="users",y="revenue",color="region",hover_data=["date","conversion"]).write_html(out/"plotly.html")
        px.line(df,x="date",y="revenue",color="region",hover_data=["users","conversion"]).write_html(out/"plotly_line.html")
        animated=df.assign(week=(df.date.dt.isocalendar().week.astype(int)))
        px.scatter(animated,x="users",y="revenue",size="users",color="region",animation_frame="week",
                   hover_data=["date","conversion"]).write_html(out/"plotly_animated.html")
    except ImportError: print("Install plotly to generate interactive plot.")
    try:
        from bokeh.plotting import figure, output_file, save
        from bokeh.layouts import column
        from bokeh.models import ColumnDataSource, HoverTool
        output_file(out/"bokeh.html")
        source=ColumnDataSource(df)
        p=figure(title="Users and revenue",x_axis_label="users",y_axis_label="revenue",tools="pan,wheel_zoom,box_select,reset")
        p.scatter("users","revenue",source=source,size=7,alpha=.5)
        p.add_tools(HoverTool(tooltips=[("date","@date{%F}"),("region","@region"),("revenue","@revenue")],formatters={"@date":"datetime"}))
        p2=figure(title="Conversion",x_axis_label="users",y_axis_label="conversion",
                  x_range=p.x_range,tools="pan,wheel_zoom,box_select,reset")
        p2.scatter("users","conversion",source=source,size=7,alpha=.5)
        save(column(p,p2))
    except ImportError: print("Install bokeh to generate interactive plot.")


if __name__=="__main__": run()
