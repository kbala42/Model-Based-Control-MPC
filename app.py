import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# -----------------------------
# Streamlit temel ayar
# -----------------------------
st.set_page_config(page_title="SA-7 Model-Based Control & MPC Demo", page_icon="🧠")

st.title("🧠 SA-7 – Model-Based Control & MPC Demo (Oda Isıtma Sistemi)")
st.write(
    """
Bu laboratuvarda aynı oda ısıtma sistemi için iki farklı denetleyiciyi karşılaştıracaksın:

1. **PID denetleyici** – anlık hataya dayalı klasik kontrol.  
2. **Basitleştirilmiş MPC-benzeri denetleyici** – sistem modelini kullanıp birkaç adım
   ileriye bakarak **toplam hatayı en aza indirmeye çalışan** kontrol.

Bu demo, gerçek endüstriyel MPC'nin basitleştirilmiş ama sezgisel bir versiyonudur.
"""
)

st.markdown("---")


# -----------------------------
# Sistem parametreleri
# -----------------------------
st.subheader("1️⃣ Sistem Parametreleri")

col_sys1, col_sys2, col_sys3 = st.columns(3)
with col_sys1:
    T_ambient = st.slider(
        "Ortam sıcaklığı (°C)",
        min_value=0.0,
        max_value=30.0,
        value=20.0,
        step=1.0,
    )
with col_sys2:
    T_set = st.slider(
        "Hedef sıcaklık (Setpoint, °C)",
        min_value=15.0,
        max_value=30.0,
        value=24.0,
        step=0.5,
    )
with col_sys3:
    tau = st.slider(
        "Sistemin zaman sabiti τ (s)",
        min_value=10.0,
        max_value=200.0,
        value=60.0,
        step=10.0,
        help="τ büyüdükçe sistem daha yavaş tepki verir.",
    )

k_heat = st.slider(
    "Isıtıcı kazancı k_heat",
    min_value=0.1,
    max_value=2.0,
    value=0.5,
    step=0.1,
    help="Aynı u için k_heat büyüdükçe oda daha hızlı ısınır.",
)

st.write(
    f"Sistem: ortam **{T_ambient:.1f}°C**, hedef **{T_set:.1f}°C**, "
    f"τ = **{tau:.0f} s**, k_heat = **{k_heat:.2f}**"
)


# -----------------------------
# PID parametreleri
# -----------------------------
st.subheader("2️⃣ PID Parametreleri (Karşılaştırma İçin)")

col_pid1, col_pid2, col_pid3 = st.columns(3)
with col_pid1:
    Kp = st.slider("Kp", 0.0, 10.0, 3.0, 0.1)
with col_pid2:
    Ki = st.slider("Ki", 0.0, 1.0, 0.2, 0.01)
with col_pid3:
    Kd = st.slider("Kd", 0.0, 2.0, 0.0, 0.1)

st.write(f"PID: **Kp = {Kp:.2f}**, **Ki = {Ki:.2f}**, **Kd = {Kd:.2f}**")


# -----------------------------
# MPC parametreleri
# -----------------------------
st.subheader("3️⃣ MPC-benzeri Denetleyici Parametreleri")

col_mpc1, col_mpc2, col_mpc3 = st.columns(3)
with col_mpc1:
    N_pred = st.slider(
        "Prediksiyon ufku N (adım)",
        min_value=1,
        max_value=20,
        value=8,
        step=1,
        help="Denetleyici her adımda N adım ileriye bakar.",
    )
with col_mpc2:
    lambda_u = st.slider(
        "Kontrol maliyeti cezası λ",
        min_value=0.0,
        max_value=5.0,
        value=0.5,
        step=0.1,
        help="λ büyüdükçe denetleyici büyük u değerlerinden kaçınır (enerjiyi korur).",
    )
with col_mpc3:
    u_step = st.slider(
        "Aday kontrol adımı (Δu aralığı)",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
        help="Aday kontrol değerleri 0, Δu, 2Δu, ... 100 şeklinde denenir.",
    )

st.caption(
    "Not: Bu demo, gerçek MPC gibi tam bir kontrol dizisini optimize etmiyor; "
    "her adımda sabit bir u değeri için N adımlık ileri simülasyon yapıp "
    "toplam maliyeti en aza indiren u'yu seçiyor."
)


# -----------------------------
# Simülasyon ayarları
# -----------------------------
st.subheader("4️⃣ Simülasyon Ayarları")

col_sim1, col_sim2 = st.columns(2)
with col_sim1:
    T_initial = st.slider(
        "Başlangıç sıcaklığı T₀ (°C)",
        min_value=0.0,
        max_value=30.0,
        value=18.0,
        step=0.5,
    )
with col_sim2:
    t_max = st.slider(
        "Toplam süre (s)",
        min_value=60.0,
        max_value=600.0,
        value=300.0,
        step=30.0,
    )

dt = st.slider(
    "Zaman adımı Δt (s)",
    min_value=0.1,
    max_value=5.0,
    value=1.0,
    step=0.1,
)

n_steps = int(t_max / dt) + 1
st.write(
    f"Simülasyon: **{t_max:.0f} s**, Δt = **{dt:.1f} s**, adım ≈ **{n_steps}**"
)


# -----------------------------
# Yardımcı: Oda modeli
# -----------------------------
def room_next_temperature(T_current, T_ambient, tau, k_heat, u, dt):
    """
    Basit oda modeli:
        dT/dt = -(T - T_ambient)/tau + k_heat * (u/100)
    """
    dTdt = -(T_current - T_ambient) / tau + k_heat * (u / 100.0)
    return T_current + dTdt * dt


# -----------------------------
# PID simülasyonu
# -----------------------------
def simulate_pid(
    T_ambient, T_set, T_initial, tau, k_heat, Kp, Ki, Kd, dt, n_steps
):
    t = np.zeros(n_steps)
    T = np.zeros(n_steps)
    u = np.zeros(n_steps)
    e = np.zeros(n_steps)

    T[0] = T_initial
    error = T_set - T[0]
    integral = 0.0
    prev_error = error

    for k in range(n_steps - 1):
        error = T_set - T[k]
        e[k] = error

        integral += error * dt
        derivative = (error - prev_error) / dt

        u_raw = Kp * error + Ki * integral + Kd * derivative
        u[k] = np.clip(u_raw, 0.0, 100.0)

        T[k + 1] = room_next_temperature(
            T[k], T_ambient, tau, k_heat, u[k], dt
        )
        t[k + 1] = t[k] + dt

        prev_error = error

    e[-1] = T_set - T[-1]
    u[-1] = u[-2]

    return t, T, u, e


# -----------------------------
# MPC-benzeri simülasyon
# -----------------------------
def simulate_simple_mpc(
    T_ambient,
    T_set,
    T_initial,
    tau,
    k_heat,
    dt,
    n_steps,
    N_pred,
    lambda_u,
    u_step,
):
    """
    Basitleştirilmiş MPC demo:

    - Aday kontrol seti: U = {0, Δu, 2Δu, ..., 100}
    - Her gerçek adımda:
        * Her u ∈ U için N_pred adım ileri simülasyon
        * Maliyet J = sum (T_k - T_set)^2 + λ (u/100)^2
        * J'yi en aza indiren u seçilir (receding horizon, sabit u varsayımı)
    """
    t = np.zeros(n_steps)
    T = np.zeros(n_steps)
    u = np.zeros(n_steps)

    T[0] = T_initial

    candidate_us = np.arange(0.0, 100.0 + u_step, u_step)

    for k in range(n_steps - 1):
        best_u = 0.0
        best_cost = float("inf")

        for u_cand in candidate_us:
            T_tmp = T[k]
            cost = 0.0
            for _ in range(N_pred):
                T_tmp = room_next_temperature(
                    T_tmp, T_ambient, tau, k_heat, u_cand, dt
                )
                cost += (T_tmp - T_set) ** 2 + lambda_u * (u_cand / 100.0) ** 2

            if cost < best_cost:
                best_cost = cost
                best_u = u_cand

        u[k] = best_u
        T[k + 1] = room_next_temperature(
            T[k], T_ambient, tau, k_heat, u[k], dt
        )
        t[k + 1] = t[k] + dt

    u[-1] = u[-2]

    return t, T, u


# -----------------------------
# Simülasyonları çalıştır
# -----------------------------
t_pid, T_pid, u_pid, e_pid = simulate_pid(
    T_ambient, T_set, T_initial, tau, k_heat, Kp, Ki, Kd, dt, n_steps
)

t_mpc, T_mpc, u_mpc = simulate_simple_mpc(
    T_ambient,
    T_set,
    T_initial,
    tau,
    k_heat,
    dt,
    n_steps,
    N_pred,
    lambda_u,
    u_step,
)


# -----------------------------
# Sıcaklık grafiği – PID vs MPC
# -----------------------------
st.markdown("---")
st.subheader("5️⃣ Sıcaklık – PID vs MPC-benzeri Denetleyici")

fig1, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(t_pid, T_pid, label="PID – T(t)")
ax1.plot(t_mpc, T_mpc, label="MPC-benzeri – T(t)")
ax1.axhline(T_set, linestyle="--", color="gray", label="Setpoint")
ax1.set_xlabel("t (s)")
ax1.set_ylabel("Sıcaklık (°C)")
ax1.set_title("Oda Sıcaklığının Zamanla Değişimi – PID vs MPC Demo")
ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
ax1.legend()

st.pyplot(fig1)


# -----------------------------
# Kontrol sinyali grafiği
# -----------------------------
st.subheader("Kontrol Sinyali u(t) – PID vs MPC-benzeri")

fig2, ax2 = plt.subplots(figsize=(7, 3))
ax2.plot(t_pid, u_pid, label="PID – u(t)")
ax2.plot(t_mpc, u_mpc, label="MPC-benzeri – u(t)")
ax2.set_xlabel("t (s)")
ax2.set_ylabel("u(t) (%)")
ax2.set_ylim(-5, 105)
ax2.set_title("Isıtıcı Gücü – PID vs MPC Demo")
ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
ax2.legend()

st.pyplot(fig2)


# -----------------------------
# İlk adımlar tablosu
# -----------------------------
st.subheader("6️⃣ İlk Adımlar Tablosu (Karşılaştırma)")

max_rows = min(20, n_steps)
df = pd.DataFrame(
    {
        "t (s)": t_pid[:max_rows],
        "T_PID": T_pid[:max_rows],
        "u_PID": u_pid[:max_rows],
        "T_MPC": T_mpc[:max_rows],
        "u_MPC": u_mpc[:max_rows],
    }
)

st.dataframe(
    df.style.format(
        {
            "t (s)": "{:.1f}",
            "T_PID": "{:.2f}",
            "u_PID": "{:.2f}",
            "T_MPC": "{:.2f}",
            "u_MPC": "{:.2f}",
        }
    )
)


# -----------------------------
# Öğretmen kutusu
# -----------------------------
st.markdown("---")
st.info(
    "Bu demo, model tabanlı kontrol ve MPC'nin temel fikrini göstermek için tasarlanmıştır: "
    "Sistemin modelini kullanarak geleceği öngörmek ve toplam hatayı en aza indiren "
    "kontrol kararlarını seçmek."
)

with st.expander("👩‍🏫 Öğretmen Kutusu – MPC Sezgisi ve Tartışma Soruları (SA-7)"):
    st.write(
        r"""
**Karşılaştırma için sorular:**

1. Aynı PID ayarları ile N_pred ve λ'yı değiştirerek:
   - MPC-benzeri denetleyici PID'e göre **daha az overshoot** veya **daha yumuşak u(t)** üretebiliyor mu?
   - N_pred küçükken (örneğin 2–3) ve büyükken (10–15) fark nedir?

2. λ değerini büyüttüğünde:
   - Kontrol sinyali u(t) daha mı küçük ve yumuşak oluyor?  
   - Hedefe ulaşma süresi uzuyor mu?

3. Gerçek endüstriyel MPC'de neler farklı olur?
   - Birden çok kontrol girişi ve kısıtlar (u sınırları, hız sınırları vb.)  
   - Gerçekten bütün kontrol dizisini optimize eden matematiksel çözücüler (QP, NLP vs.)  
   - Yine de temel fikir aynı:
     **model + ileriye bak + toplam maliyeti minimize et + her adımda yeniden çöz**.

4. Tartışma:
   - Hangi durumlarda *sadece PID* yeterli olur?  
   - Hangi durumlarda *model tabanlı / MPC* gibi daha akıllı denetleyicilere ihtiyaç duyarız?
     (Örneğin: çoklu giriş/çıkışlı sistemler, kısıtlar, enerji maliyeti, yavaş prosesler vb.)
"""
    )

st.caption(
    "SA-7: Bu modül, PID ile model tabanlı kontrol (MPC) arasındaki temel farkı "
    "lise/üniversite seviyesi için sezgisel bir örnekle gösterir."
)
