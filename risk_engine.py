import pandas as pd
import numpy as np

REQUIRED_COLUMNS = [
    "transaction_id","timestamp","sender_account","receiver_account",
    "amount","channel","city","sender_account_age_days"
]

def analyze_transactions(data):
    df=data.copy()
    df["timestamp"]=pd.to_datetime(df["timestamp"],errors="coerce")
    df["amount"]=pd.to_numeric(df["amount"],errors="coerce").fillna(0).clip(lower=0)
    df["sender_account_age_days"]=pd.to_numeric(df["sender_account_age_days"],errors="coerce")
    df["sender_account"]=df["sender_account"].astype(str)
    df["receiver_account"]=df["receiver_account"].astype(str)
    df=df.dropna(subset=["timestamp"]).copy()
    if df.empty: raise ValueError("В CSV нет корректных дат и времени.")
    df=df.sort_values("timestamp").reset_index(drop=True)

    # Account-level baselines and activity windows
    sender_median=df.groupby("sender_account")["amount"].median().replace(0,np.nan)
    df["sender_median"]=df.sender_account.map(sender_median)
    df["amount_ratio"]=(df.amount/df.sender_median).replace([np.inf,-np.inf],np.nan).fillna(1)

    incoming=df.groupby("receiver_account").size()
    distinct_senders=df.groupby("receiver_account").sender_account.nunique()
    outgoing=df.groupby("sender_account").size()
    distinct_receivers=df.groupby("sender_account").receiver_account.nunique()

    # Time-of-day and rapid outgoing dispersion feature
    df["hour"]=df.timestamp.dt.hour
    df["night"]=df.hour.isin([0,1,2,3,4,5,23])
    df["new_receiver"]=~df.receiver_account.isin(set(df.sender_account.unique()))
    # Incoming-to-outgoing transit within 60 minutes
    outgoing_times={a:g.timestamp.sort_values().tolist() for a,g in df.groupby("sender_account")}
    transit=[]
    for r in df.itertuples():
        later=[t for t in outgoing_times.get(r.receiver_account,[]) if r.timestamp <= t <= r.timestamp+pd.Timedelta(minutes=60)]
        transit.append(bool(later))
    df["fast_transit"]=transit

    # Own feature: rapid fan-out. A receiver that starts forwarding to >=3
    # different accounts within 15 minutes may be splitting funds across a network.
    fanout=[]
    for r in df.itertuples():
        window=df[(df.sender_account==r.receiver_account) &
                  (df.timestamp>=r.timestamp) &
                  (df.timestamp<=r.timestamp+pd.Timedelta(minutes=15))]
        fanout.append(window.receiver_account.nunique())
    df["rapid_fanout"]=fanout

    # Scores are additive, capped at 100; city/channel/account age are never sole triggers.
    scores=[]; reasons=[]
    for r in df.itertuples():
        s=0; why=[]
        if r.amount_ratio >= 5:
            s+=28; why.append(f"сумма в {r.amount_ratio:.1f} раза выше медианной для отправителя")
        elif r.amount_ratio >= 3:
            s+=18; why.append(f"сумма в {r.amount_ratio:.1f} раза выше медианной для отправителя")
        if r.night:
            s+=12; why.append("операция совершена поздно ночью")
        if r.fast_transit:
            s+=22; why.append("получатель быстро переводит поступившие средства дальше")
        if r.rapid_fanout >= 3:
            s+=25; why.append(f"получатель за 15 минут переводит деньги минимум на {r.rapid_fanout} разных счетов (быстрое разветвление)")
        if pd.notna(r.sender_account_age_days) and r.sender_account_age_days <= 14 and r.amount >= df.amount.quantile(.90):
            s+=10; why.append("недавно открытый счёт отправляет сумму из верхнего диапазона датасета")
        if distinct_senders.get(r.receiver_account,0) >= 4:
            s+=15; why.append("на счёт поступают переводы от нескольких разных отправителей")
        scores.append(min(100,s))
        reasons.append("; ".join(why[:3]) if why else "явных сигналов по используемым правилам не обнаружено")
    df["risk_score"]=scores
    df["risk_level"]=pd.cut(df.risk_score,[-1,39,69,100],labels=["Низкий","Средний","Высокий"]).astype(str)
    df["risk_reasons"]=reasons

    # Account risk: max transaction risk plus bounded activity evidence.
    out_risk=df.groupby("sender_account").risk_score.max()
    in_risk=df.groupby("receiver_account").risk_score.max()
    account_names=sorted(set(df.sender_account)|set(df.receiver_account))
    rows=[]
    for a in account_names:
        base=max(int(out_risk.get(a,0)),int(in_risk.get(a,0)))
        inbound=int(incoming.get(a,0)); outbound=int(outgoing.get(a,0))
        diversity=int(distinct_senders.get(a,0))
        extra=min(15,max(0,(inbound+outbound-8)*2)) + (5 if diversity>=4 else 0)
        score=min(100,base+extra)
        rows.append({"account":a,"account_risk_score":score,
                     "risk_level":"Низкий" if score<40 else ("Средний" if score<70 else "Высокий"),
                     "incoming":inbound,"outgoing":outbound,"unique_senders":diversity})
    accounts=pd.DataFrame(rows)
    return df,accounts
