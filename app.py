import streamlit as st
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
from risk_engine import analyze_transactions, REQUIRED_COLUMNS

st.set_page_config(page_title="SAYAT | TRACE Lite", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.main {background:#f5f8fc}
[data-testid="stMetric"] {background:white;border:1px solid #e3eaf3;padding:14px;border-radius:14px}
.block-container {padding-top:1.5rem}
</style>
""", unsafe_allow_html=True)

st.title("🔎 SAYAT — TRACE Lite")
st.caption("Follow the money. Reveal the network. Protect the people.")
st.info("Риск-скор — это подсказка для аналитика, а не доказательство нарушения. Решение о дальнейшей проверке принимает человек.")

uploaded = st.file_uploader("Загрузите CSV с транзакциями", type=["csv"])
if uploaded is None:
    st.markdown("### Начало работы")
    st.write("Загрузите `transactions.csv`. Приложение проверит структуру файла, рассчитает риски и построит граф связей.")
    st.write("Ожидаемые колонки:")
    st.code(", ".join(REQUIRED_COLUMNS))
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Не удалось прочитать CSV: {e}")
    st.stop()

missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
if missing:
    st.error("В файле отсутствуют обязательные колонки: " + ", ".join(missing))
    st.stop()

try:
    tx, accounts = analyze_transactions(raw)
except Exception as e:
    st.error(f"Ошибка обработки данных: {e}")
    st.stop()

st.success(f"Файл загружен: {len(tx):,} транзакций обработано.")
total_accounts = len(set(tx.sender_account.astype(str)) | set(tx.receiver_account.astype(str)))
total_amount = pd.to_numeric(tx.amount, errors="coerce").fillna(0).sum()
high_count = int((tx.risk_score >= 70).sum())
c1,c2,c3,c4 = st.columns(4)
c1.metric("Транзакции", f"{len(tx):,}")
c2.metric("Уникальные счета", f"{total_accounts:,}")
c3.metric("Общий объём", f"{total_amount:,.0f} ₸")
c4.metric("Высокий риск", f"{high_count:,}")

tabs=st.tabs(["Overview","Transactions","Risk Intelligence","Network Explorer"])
with tabs[0]:
    st.subheader("Обзор активности")
    left,right=st.columns(2)
    with left:
        st.write("Распределение операций по уровню риска")
        counts=tx.risk_level.value_counts().reindex(["Низкий","Средний","Высокий"]).fillna(0)
        st.bar_chart(counts)
    with right:
        st.write("Топ-10 счетов по риску")
        st.dataframe(accounts.sort_values("account_risk_score",ascending=False).head(10), use_container_width=True, hide_index=True)
    st.caption("Все данные должны быть вымышленными или специально подготовленными для учебного демо.")

with tabs[1]:
    st.subheader("Журнал транзакций")
    min_score=int(st.slider("Минимальный риск-скор",0,100,0))
    view=tx[tx.risk_score>=min_score].sort_values("risk_score",ascending=False)
    st.dataframe(view[["transaction_id","timestamp","sender_account","receiver_account","amount","channel","city","risk_score","risk_level","risk_reasons"]],use_container_width=True,hide_index=True)
    st.download_button("Скачать полный results.csv", tx[["transaction_id","risk_score"]].to_csv(index=False).encode("utf-8"), "results.csv", "text/csv")

with tabs[2]:
    st.subheader("Risk Intelligence")
    st.write("Оценка каждой операции: 0–100. Высокий риск начинается с 70.")
    high=tx[tx.risk_score>=70].sort_values("risk_score",ascending=False)
    if high.empty:
        st.success("При текущих правилах операций с высоким риском не обнаружено.")
    else:
        for _,r in high.head(30).iterrows():
            with st.expander(f'{r.transaction_id} · {r.risk_score}/100 · {r.sender_account} → {r.receiver_account}'):
                st.write(f"**Сумма:** {r.amount:,.0f} ₸")
                st.write(f"**Причины:** {r.risk_reasons}")
                st.checkbox("Отметить для проверки", key=f"review_{r.transaction_id}")
    st.download_button("Экспорт оценок всех операций", tx[["transaction_id","risk_score"]].to_csv(index=False).encode("utf-8"), "results.csv", "text/csv")

with tabs[3]:
    st.subheader("Network Explorer")
    all_nodes=sorted(set(tx.sender_account.astype(str)) | set(tx.receiver_account.astype(str)))
    chosen=st.selectbox("Выберите счёт для исследования", all_nodes)
    depth=st.radio("Глубина связей", [1,2], horizontal=True)
    G=nx.DiGraph()
    for _,r in tx.iterrows():
        G.add_edge(str(r.sender_account),str(r.receiver_account),amount=float(r.amount),tx=str(r.transaction_id))
    if chosen in G:
        neighbors=set([chosen])
        frontier={chosen}
        for _ in range(depth):
            nxt=set()
            for n in frontier:
                nxt.update(G.successors(n)); nxt.update(G.predecessors(n))
            nxt-=neighbors
            neighbors|=nxt; frontier=nxt
        H=G.subgraph(neighbors).copy()
        pos=nx.spring_layout(H,seed=17,k=0.9)
        node_risk=accounts.set_index("account")["account_risk_score"].to_dict()
        edge_x=[]; edge_y=[]
        for u,v in H.edges():
            x0,y0=pos[u]; x1,y1=pos[v]
            edge_x += [x0,x1,None]; edge_y += [y0,y1,None]
        edge_trace=go.Scatter(x=edge_x,y=edge_y,mode="lines",line=dict(width=1,color="#9aa9bb"),hoverinfo="none")
        node_x=[]; node_y=[]; texts=[]; sizes=[]; colorscale=[]
        for n in H.nodes():
            x,y=pos[n]; score=int(node_risk.get(n,0))
            node_x.append(x);node_y.append(y)
            texts.append(f"{n}<br>Риск счёта: {score}/100")
            sizes.append(22 if n==chosen else 13+score/10)
            colorscale.append(score)
        node_trace=go.Scatter(x=node_x,y=node_y,mode="markers+text",text=list(H.nodes()),textposition="top center",
            hovertext=texts,hoverinfo="text",marker=dict(size=sizes,color=colorscale,colorscale="RdYlGn_r",cmin=0,cmax=100,
            line=dict(width=1,color="white"),showscale=True,colorbar=dict(title="Риск")))
        fig=go.Figure(data=[edge_trace,node_trace])
        fig.update_layout(height=600,showlegend=False,margin=dict(l=10,r=10,t=20,b=10),paper_bgcolor="white",
            xaxis=dict(visible=False),yaxis=dict(visible=False))
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Стрелки показывают направление перевода. Цвет узла отражает рассчитанный риск счёта.")
        chains=[]
        for source in H.nodes():
            if source==chosen: continue
            try:
                p=nx.shortest_path(H,chosen,source)
                if 3 <= len(p) <= 4: chains.append(" → ".join(p))
            except nx.NetworkXNoPath: pass
        if chains:
            st.write("Возможные цепочки от выбранного счёта:")
            for p in chains[:10]: st.code(p)
    else:
        st.warning("Для этого счёта нет связей в данных.")
