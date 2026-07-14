import streamlit as st
import geopandas as gpd
import pandas as pd
import folium
from streamlit_folium import st_folium
from folium.plugins import HeatMap
from scipy.spatial import cKDTree
import numpy as np

st.set_page_config(page_title="Peta Faskes Kota Bogor", page_icon="🩺",
                    layout="wide", initial_sidebar_state="expanded")

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ── Load data ──
@st.cache_data
def load_data():
    faskes = gpd.read_file("data/faskes_bogor.geojson")
    kecamatan = gpd.read_file("data/kecamatan_bogor_enriched.geojson")
    gap = gpd.read_file("data/gap_area.geojson")
    rekomendasi = gpd.read_file("data/rekomendasi_lokasi.geojson")
    return faskes, kecamatan, gap, rekomendasi

faskes, kecamatan, gap, rekomendasi = load_data()

WARNA_JENIS = {
    "Rumah Sakit": "#FF6B6B", "Klinik": "#FFB84D",
    "Apotek": "#5EC8FF", "Praktik Dokter": "#CBFF4D"
}


# ── Sidebar: filter & kontrol layer ──
with st.sidebar:
    st.markdown("### 🩺 KONTROL PETA")
    st.markdown('<div class="coord-readout">KOTA BOGOR · -6.597, 106.806</div>', unsafe_allow_html=True)
    st.divider()

    cari_nama = st.text_input("🔎 Cari nama faskes")

    jenis_pilihan = st.multiselect(
        "Jenis Faskes", options=faskes["jenis"].unique().tolist(),
        default=faskes["jenis"].unique().tolist()
    )
    kecamatan_pilihan = st.multiselect(
        "Kecamatan", options=kecamatan["nama_kec"].tolist(),
        default=kecamatan["nama_kec"].tolist()
    )

    st.divider()
    st.markdown("**Layer Peta**")
    show_choropleth = st.checkbox("Choropleth rasio faskes", value=True)
    show_buffer_info = st.checkbox("Info jangkauan layanan", value=True)
    show_heatmap = st.checkbox("Heatmap kepadatan", value=False)
    show_gap = st.checkbox("Area gap (kurang terlayani)", value=True)
    show_rekomendasi = st.checkbox("Rekomendasi lokasi baru", value=True)

faskes_filtered = faskes[
    faskes["jenis"].isin(jenis_pilihan) & faskes["nama_kec"].isin(kecamatan_pilihan)
]
if cari_nama:
    faskes_filtered = faskes_filtered[faskes_filtered["nama"].str.contains(cari_nama, case=False, na=False)]


# ── Hero header ──
st.markdown(f"""
<div class="hero-header">
    <h1>🩺 <span class="hero-title-accent">Peta & Analisis Aksesibilitas Fasilitas Kesehatan</span></h1>
    <p class="hero-sub">Kota Bogor · Data 2025 · Analisis spasial jangkauan layanan kesehatan berbasis Python</p>
</div>
""", unsafe_allow_html=True)


# ── KPI cards ──
kec_terburuk = kecamatan.loc[kecamatan["rasio_faskes_per_10rb_penduduk"].idxmin()]
kec_terbaik = kecamatan.loc[kecamatan["rasio_faskes_per_10rb_penduduk"].idxmax()]
rata_cover = kecamatan["persen_wilayah_terlayani"].mean()

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-icon">🏥</div>
        <div class="kpi-label">Total Faskes</div>
        <div class="kpi-value">{len(faskes)}</div>
        <div class="kpi-sub">6 kecamatan</div></div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-icon">📡</div>
        <div class="kpi-label">Rata-rata Cakupan Wilayah</div>
        <div class="kpi-value">{rata_cover:.0f}%</div>
        <div class="kpi-sub">radius layanan 2 km</div></div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-icon">✅</div>
        <div class="kpi-label">Kecamatan Terbaik</div>
        <div class="kpi-value" style="font-size:1.2rem;">{kec_terbaik['nama_kec']}</div>
        <div class="kpi-sub">{kec_terbaik['rasio_faskes_per_10rb_penduduk']:.2f} / 10rb pddk</div></div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card warn">
        <div class="kpi-icon">⚠️</div>
        <div class="kpi-label">Perlu Perhatian</div>
        <div class="kpi-value" style="font-size:1.2rem;">{kec_terburuk['nama_kec']}</div>
        <div class="kpi-sub">{kec_terburuk['rasio_faskes_per_10rb_penduduk']:.2f} / 10rb pddk</div></div>""", unsafe_allow_html=True)

st.write("")

# ── Stat strip ala referensi (angka besar dipisah garis) ──
total_penduduk = int(kecamatan["jumlah_penduduk"].sum())
st.markdown(f"""
<div class="stat-strip">
    <div class="stat-item"><div class="stat-num">{len(faskes)}</div><div class="stat-label">Total Faskes</div></div>
    <div class="stat-item"><div class="stat-num">{total_penduduk/1000:.0f}K</div><div class="stat-label">Total Penduduk</div></div>
    <div class="stat-item"><div class="stat-num">{len(gap)}</div><div class="stat-label">Area Gap Ditemukan</div></div>
    <div class="stat-item"><div class="stat-num">{rata_cover:.0f}%</div><div class="stat-label">Rata-rata Cakupan</div></div>
</div>
""", unsafe_allow_html=True)


# ── Tabs ──
tab_peta, tab_dashboard, tab_tentang = st.tabs(["🗺️ Peta Interaktif", "📊 Dashboard & Insight", "ℹ️ Tentang"])


# ══════════════════ TAB 1: PETA ══════════════════
with tab_peta:
    col_map, col_side = st.columns([2.5, 1])

    with col_map:
        st.markdown('<div class="map-frame">', unsafe_allow_html=True)
        m = folium.Map(location=[-6.597, 106.806], zoom_start=12, tiles="CartoDB dark_matter")

        if show_choropleth:
            folium.Choropleth(
                geo_data=kecamatan, data=kecamatan,
                columns=["nama_kec", "rasio_faskes_per_10rb_penduduk"],
                key_on="feature.properties.nama_kec",
                fill_color="YlGn", fill_opacity=0.55, line_opacity=0.3,
                legend_name="Rasio Faskes per 10.000 Penduduk"
            ).add_to(m)

        if show_buffer_info:
            folium.GeoJson(
                kecamatan,
                style_function=lambda x: {"fillOpacity": 0, "color": "#CBFF4D", "weight": 1},
                tooltip=folium.GeoJsonTooltip(
                    fields=["nama_kec", "persen_wilayah_terlayani", "jumlah_faskes"],
                    aliases=["Kecamatan:", "% Wilayah Terlayani:", "Jumlah Faskes:"]
                )
            ).add_to(m)

        for _, row in faskes_filtered.iterrows():
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x], radius=5,
                color=WARNA_JENIS.get(row["jenis"], "gray"),
                fill=True, fill_opacity=0.85,
                popup=f"<b>{row['nama']}</b><br>{row['jenis']}<br>{row['nama_kec']}"
            ).add_to(m)

        if show_heatmap:
            heat_data = [[row.geometry.y, row.geometry.x] for _, row in faskes_filtered.iterrows()]
            HeatMap(heat_data, radius=15).add_to(m)

        if show_gap:
            folium.GeoJson(
                gap,
                style_function=lambda x: {"fillColor": "#FF6B6B", "color": "#FF6B6B", "fillOpacity": 0.35, "weight": 1},
                tooltip=folium.GeoJsonTooltip(fields=["luas_km2"], aliases=["Luas gap (km²):"])
            ).add_to(m)

        if show_rekomendasi:
            for _, row in rekomendasi.iterrows():
                folium.Marker(
                    location=[row.geometry.y, row.geometry.x],
                    icon=folium.Icon(color="beige", icon="plus", prefix="fa"),
                    popup=f"Kandidat lokasi baru<br>Area gap: {row['luas_km2']:.2f} km²"
                ).add_to(m)

        map_data = st_folium(m, width=None, height=520, returned_objects=["last_clicked"])
        st.markdown('</div>', unsafe_allow_html=True)

        # legenda visual
        legend_html = "".join(
            f'<span class="legend-chip"><span class="legend-dot" style="background:{c}"></span>{j}</span>'
            for j, c in WARNA_JENIS.items()
        )
        st.markdown(f'<div style="margin-top:0.6rem;">{legend_html}'
                     f'<span class="legend-chip"><span class="legend-dot" style="background:#FF6B6B;opacity:0.6"></span>Area Gap</span>'
                     f'<span class="legend-chip"><span class="legend-dot" style="background:#CBFF4D;opacity:0.4"></span>Batas Kecamatan</span>'
                     f'</div>', unsafe_allow_html=True)

    with col_side:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown("**📍 Cari Faskes Terdekat**")
        st.caption("Klik di mana saja pada peta")

        faskes_proj = faskes.to_crs(epsg=32748)
        tree = cKDTree(np.array(list(zip(faskes_proj.geometry.x, faskes_proj.geometry.y))))

        if map_data and map_data.get("last_clicked"):
            lat, lon = map_data["last_clicked"]["lat"], map_data["last_clicked"]["lng"]
            titik = gpd.GeoSeries([gpd.points_from_xy([lon], [lat])[0]], crs="EPSG:4326").to_crs(epsg=32748)
            jarak, idx = tree.query([titik.geometry.x.iloc[0], titik.geometry.y.iloc[0]])
            terdekat = faskes.iloc[idx]
            st.success(f"**{terdekat['nama']}**\n\n{terdekat['jenis']} · {jarak:.0f} meter")
        else:
            st.info("Belum ada titik diklik")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown(f"**Faskes Terfilter: {len(faskes_filtered)}**")
        for jenis, warna in WARNA_JENIS.items():
            jumlah = len(faskes_filtered[faskes_filtered["jenis"] == jenis])
            st.markdown(f'<div class="rank-row"><span class="rank-name">'
                        f'<span class="legend-dot" style="background:{warna}"></span> {jenis}</span>'
                        f'<span class="rank-value">{jumlah}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        csv = faskes_filtered.drop(columns="geometry").to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download data (CSV)", csv, "faskes_bogor_filtered.csv", "text/csv", use_container_width=True)


# ══════════════════ TAB 2: DASHBOARD ══════════════════
with tab_dashboard:
    st.markdown('<div class="section-title">📊 Rasio Faskes per Kecamatan</div>', unsafe_allow_html=True)
    col_chart, col_rank = st.columns([1.6, 1])

    with col_chart:
        chart_data = kecamatan.set_index("nama_kec")[["jumlah_faskes"]].sort_values("jumlah_faskes")
        st.bar_chart(chart_data, color="#CBFF4D")

        chart_data2 = kecamatan.set_index("nama_kec")[["persen_wilayah_terlayani"]].sort_values("persen_wilayah_terlayani")
        st.caption("Persentase wilayah yang terlayani radius 2 km dari faskes terdekat")
        st.bar_chart(chart_data2, color="#FF6B6B")

    with col_rank:
        st.markdown("**🏆 Ranking Rasio Faskes / 10rb Penduduk**")
        ranking = kecamatan.sort_values("rasio_faskes_per_10rb_penduduk", ascending=False)
        for _, row in ranking.iterrows():
            st.markdown(f'<div class="rank-row"><span class="rank-name">{row["nama_kec"]}</span>'
                        f'<span class="rank-value">{row["rasio_faskes_per_10rb_penduduk"]:.2f}</span></div>',
                        unsafe_allow_html=True)

        st.write("")
        st.markdown(f"""<div class="insight-card">
        💡 <b>Insight:</b> {kec_terburuk['nama_kec']} memiliki rasio faskes terendah
        ({kec_terburuk['rasio_faskes_per_10rb_penduduk']:.2f} per 10.000 penduduk) dari total
        {int(kec_terburuk['jumlah_penduduk']):,} penduduk. Area ini jadi kandidat prioritas
        penambahan fasilitas kesehatan baru.
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">🗂️ Tabel Lengkap Kecamatan</div>', unsafe_allow_html=True)
    tabel_tampil = kecamatan[["nama_kec", "jumlah_penduduk", "jumlah_faskes",
                               "rasio_faskes_per_10rb_penduduk", "persen_wilayah_terlayani"]].copy()
    tabel_tampil.columns = ["Kecamatan", "Jumlah Penduduk", "Jumlah Faskes",
                             "Rasio/10rb Penduduk", "% Wilayah Terlayani"]
    st.dataframe(tabel_tampil, use_container_width=True, hide_index=True)


# ══════════════════ TAB 3: TENTANG ══════════════════
with tab_tentang:
    st.markdown('<div class="section-title">ℹ️ Tentang Proyek Ini</div>', unsafe_allow_html=True)

    colA, colB = st.columns(2)
    with colA:
        st.markdown("""
**What** — Sebaran fasilitas kesehatan (RS, Klinik, Apotek, Praktik Dokter) di Kota Bogor

**Where** — Kota Bogor, 6 kecamatan (Bogor Selatan, Timur, Utara, Tengah, Barat, Tanah Sareal)

**When** — Data tahun 2025 (data penduduk: proyeksi BPS 2024)

**Why** — Mengetahui pemerataan akses layanan kesehatan antar kecamatan
""")
    with colB:
        st.markdown("""
**Who** — Dinas Kesehatan Kota Bogor, Pemerintah Kota Bogor, masyarakat umum

**How** — GeoPandas untuk analisis spasial, buffer & gap analysis untuk cakupan layanan,
KDTree untuk pencarian faskes terdekat, divisualisasikan dengan Folium & Streamlit

**Sumber Data** — OpenStreetMap (Overpass API), BPS Kota Bogor
""")

    st.markdown('<div class="section-title">🔬 Metodologi Analisis Spasial</div>', unsafe_allow_html=True)
    st.markdown("""
1. **Pengumpulan data** — titik faskes ditarik dari OpenStreetMap, batas kecamatan dari OSM administrative boundary
2. **Spatial join** — tiap titik faskes ditempelkan ke kecamatan yang memuatnya
3. **Buffer analysis** — radius layanan 2 km per faskes, dihitung persentase wilayah ter-cover
4. **Gap analysis** — area di luar seluruh buffer diidentifikasi sebagai kandidat lokasi faskes baru
5. **Nearest facility analysis** — KDTree untuk pencarian faskes terdekat dari titik mana pun secara real-time
""")

    st.markdown("""<div class="insight-card">
    ⚠️ <b>Keterbatasan data:</b> data dari OpenStreetMap bergantung pada kelengkapan pemetaan komunitas —
    beberapa kecamatan (seperti Tanah Sareal) kemungkinan under-mapped, sehingga rasio yang tampak rendah
    tidak selalu mencerminkan kondisi riil di lapangan.
    </div>""", unsafe_allow_html=True)
