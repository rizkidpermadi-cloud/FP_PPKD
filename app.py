# ============================================================
# ENERGIQ — Intelligent Energy Question Answering System
# ============================================================
# Powered by LangChain + Groq + FAISS + Plotly
# ============================================================

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import io
import os
from rag_pipeline import build_rag_pipeline, build_pdf_rag_pipeline, summarize_text

# ── Konfigurasi Halaman ────────────────────────────────────────────────
st.set_page_config(
    page_title="EnergiQ - Intelligent Energy QA System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Desain & Tema (CSS Kustom) ─────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Global Styles */
    .stApp {
        background-color: #0b0f17;
        color: #e6edf3;
    }
    
    /* Header & Branding */
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #10b981 0%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #8b949e;
        margin-bottom: 25px;
    }
    
    /* Card Premium */
    .energy-card {
        background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
        transition: all 0.3s ease;
    }
    .energy-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.15);
        border-color: #10b981;
    }
    
    /* Glossary Card */
    .glossary-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 15px;
        height: 100%;
        transition: all 0.2s ease;
    }
    .glossary-card:hover {
        border-color: #34d399;
        box-shadow: 0 4px 12px rgba(52, 211, 153, 0.1);
        transform: translateY(-2px);
    }
    .glossary-term {
        font-weight: 700;
        color: #34d399;
        font-size: 1.1rem;
        margin-bottom: 5px;
    }
    
    /* KPI Metrics */
    .kpi-container {
        display: flex;
        justify-content: space-between;
        gap: 15px;
        margin-bottom: 25px;
    }
    .kpi-card {
        flex: 1;
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .kpi-card:hover {
        border-color: #10b981;
    }
    .kpi-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #10b981;
    }
    .kpi-lbl {
        font-size: 0.8rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ── Load RAG Pipeline Baseline ──────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_base_pipeline():
    return build_rag_pipeline()

# ── Load RAG Pipeline PDF ───────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pdf_pipeline(file_bytes, file_name, merge_with_base):
    file_like = io.BytesIO(file_bytes)
    file_like.name = file_name
    return build_pdf_rag_pipeline(file_like, merge_with_base)

# Inisialisasi status awal
if "pipeline_loaded" not in st.session_state:
    with st.status("Menginisialisasi Sistem EnergiQ...", expanded=True) as status:
        st.write("Membaca basis pengetahuan energi nasional...")
        st.write("Membangun index vektor FAISS...")
        st.write("Menghubungkan ke engine LLM Llama-3.3...")
        chain, num_chunks = load_base_pipeline()
        st.session_state.chain = chain
        st.session_state.num_chunks = num_chunks
        st.session_state.pipeline_loaded = True
        status.update(label="Sistem EnergiQ Siap!", state="complete")

# Inisialisasi riwayat percakapan
if "messages" not in st.session_state:
    st.session_state.messages = []

# Penanganan FAQ click-to-ask
if "faq_question" in st.session_state and st.session_state.faq_question:
    question_to_ask = st.session_state.faq_question
    # Append user message
    st.session_state.messages.append({"role": "user", "content": question_to_ask})
    # Jalankan Q&A
    chain = st.session_state.chain
    result = chain.invoke({"query": question_to_ask})
    answer = result["result"]
    source_docs = result["source_documents"]
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": source_docs
    })
    # Reset FAQ question
    st.session_state.faq_question = None

# ── Sidebar ────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/external-flat-icons-inmotus-design/67/external-Energy-eco-friendly-flat-icons-inmotus-design.png", width=60)
    st.markdown("### **EnergiQ AI System**")
    st.caption("Intelligent Energy Question Answering & Analytical System")
    
    st.divider()
    
    st.subheader("📁 Unggah Dokumen Rujukan")
    uploaded_file = st.file_uploader(
        "Unggah Laporan PLN, Regulasi, RUPTL, atau Jurnal (PDF/TXT)",
        type=["pdf", "txt"]
    )
    
    merge_with_base = False
    if uploaded_file:
        st.success(f"✓ Dokumen aktif: **{uploaded_file.name}**")
        merge_with_base = st.checkbox("Gabungkan dengan basis data sistem", value=True)
        
        # Baca bytes file untuk cache key
        file_bytes = uploaded_file.getvalue()
        
        # Load PDF RAG
        if uploaded_file.name.endswith(".pdf"):
            with st.spinner("Mengindeks dokumen PDF..."):
                pdf_chain, num_pdf_chunks, pdf_text = load_pdf_pipeline(
                    file_bytes, uploaded_file.name, merge_with_base
                )
                st.session_state.active_chain = pdf_chain
                st.session_state.uploaded_text = pdf_text
                st.session_state.has_upload = True
                st.info(f"Berhasil mengindeks {num_pdf_chunks} potongan dari PDF.")
        else:
            # Txt file loader
            txt_content = file_bytes.decode("utf-8")
            from langchain.schema import Document
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from langchain_community.vectorstores import FAISS
            from rag_pipeline import get_embeddings
            
            splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
            doc = Document(page_content=txt_content, metadata={"source": uploaded_file.name})
            txt_chunks = splitter.split_documents([doc])
            
            if merge_with_base:
                from rag_pipeline import get_base_chunks
                final_chunks = get_base_chunks() + txt_chunks
            else:
                final_chunks = txt_chunks
                
            embeddings = get_embeddings()
            vectorstore = FAISS.from_documents(final_chunks, embeddings)
            
            from langchain_groq import ChatGroq
            from langchain.chains import RetrievalQA
            from langchain.prompts import PromptTemplate
            from rag_pipeline import SYSTEM_PROMPT_TEMPLATE, LLM_MODEL
            
            llm = ChatGroq(model=LLM_MODEL, temperature=0.3, api_key=os.getenv("GROQ_API_KEY"))
            prompt = PromptTemplate(template=SYSTEM_PROMPT_TEMPLATE, input_variables=["context", "question"])
            txt_chain = RetrievalQA.from_chain_type(
                llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
                return_source_documents=True, chain_type_kwargs={"prompt": prompt}
            )
            
            st.session_state.active_chain = txt_chain
            st.session_state.uploaded_text = txt_content
            st.session_state.has_upload = True
            st.info(f"Berhasil mengindeks {len(txt_chunks)} potongan dari file TXT.")
            
        # Opsi Ringkasan Cepat
        if st.button("📝 Ringkas Dokumen Ini", use_container_width=True):
            with st.spinner("Membuat ringkasan laporan..."):
                ringkasan = summarize_text(st.session_state.uploaded_text)
                # Tambahkan ringkasan ke chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"### 📝 Ringkasan Dokumen: **{uploaded_file.name}**\n\n{ringkasan}",
                    "sources": []
                })
                st.toast("Ringkasan berhasil ditambahkan ke riwayat chat!")
    else:
        st.session_state.active_chain = st.session_state.chain
        st.session_state.has_upload = False
        st.session_state.uploaded_text = None
        
    st.divider()
    
    st.subheader("⚙️ Status Engine RAG")
    st.markdown(
        f"- **Vektor Database**: FAISS (Lokal)\n"
        f"- **Model Bahasa**: Llama 3.3 (Groq)\n"
        f"- **Basis Data Sistem**: {st.session_state.num_chunks} chunks\n"
        f"- **Sumber Aktif**: {'Kombinasi / Dokumen Unggahan' if st.session_state.has_upload else 'Sistem Utama'}"
    )
    
    st.divider()
    
    if st.button("🔄 Reset Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main Content Area ──────────────────────────────────────────────────
st.markdown("<div class='main-title'>⚡ EnergiQ</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Intelligent Energy Question Answering & Analytics System</div>", unsafe_allow_html=True)

# Tabs menu
tab_chat, tab_dashboard, tab_solar, tab_glossary = st.tabs([
    "💬 Chatbot AI & Asisten Dokumen", 
    "📊 Dashboard Statistik", 
    "☀️ Simulasi Panel Surya", 
    "📚 Glosarium & FAQ Pintar"
])

# ── TAB 1: Chatbot AI & Asisten Dokumen ───────────────────────────────
with tab_chat:
    # Alert status unggahan
    if st.session_state.has_upload:
        st.info(
            f"ℹ️ **Mode Dokumen Aktif**: Pertanyaan Anda akan dijawab menggunakan "
            f"rujukan dari **{uploaded_file.name}** "
            f"{'dan basis data EnergiQ' if merge_with_base else 'saja'}."
        )
    else:
        if not st.session_state.messages:
            st.markdown(
                """
                <div class='energy-card'>
                    <h4>Selamat datang di EnergiQ!</h4>
                    <p>Tanyakan apa saja seputar sektor energi, atau unggah dokumen rujukan di sidebar untuk dianalisis. Contoh pertanyaan:</p>
                    <ul>
                        <li><i>"Bagaimana cara kerja PLTS Terapung?"</i></li>
                        <li><i>"Berapa target bauran energi nasional di tahun 2025?"</i></li>
                        <li><i>"Apa yang dimaksud dengan Carbon Capture and Storage?"</i></li>
                        <li><i>"Bandingkan karakteristik energi surya dan panas bumi di Indonesia."</i></li>
                    </ul>
                </div>
                """, 
                unsafe_allow_html=True
            )
            
    # Tampilkan Riwayat Percakapan
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message and message["sources"]:
                with st.expander("🔍 Lihat Referensi Kutipan"):
                    for idx, doc in enumerate(message["sources"], 1):
                        src = doc.metadata.get("source", "Basis Pengetahuan")
                        st.markdown(f"**[{idx}] Rujukan: `{src}`**")
                        st.caption(doc.page_content)
                        st.divider()

    # Input User
    if user_input := st.chat_input("Masukkan pertanyaan Anda mengenai sektor energi..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
            
        with st.chat_message("assistant"):
            with st.spinner("Menganalisis basis data..."):
                active_chain = st.session_state.active_chain
                result = active_chain.invoke({"query": user_input})
                answer = result["result"]
                source_docs = result["source_documents"]
                
            st.markdown(answer)
            if source_docs:
                with st.expander("🔍 Lihat Referensi Kutipan"):
                    for idx, doc in enumerate(source_docs, 1):
                        src = doc.metadata.get("source", "Basis Pengetahuan")
                        st.markdown(f"**[{idx}] Rujukan: `{src}`**")
                        st.caption(doc.page_content)
                        st.divider()
                        
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": source_docs
            })

# ── TAB 2: Dashboard Statistik & Analitik ─────────────────────────────
with tab_dashboard:
    # KPI metrics row
    st.markdown(
        """
        <div class='kpi-container'>
            <div class='kpi-card'>
                <div class='kpi-val'>83.2 GW</div>
                <div class='kpi-lbl'>Total Kapasitas Terpasang</div>
            </div>
            <div class='kpi-card'>
                <div class='kpi-val'>13.1%</div>
                <div class='kpi-lbl'>Bauran EBT Aktual (2024)</div>
            </div>
            <div class='kpi-card'>
                <div class='kpi-val'>23.0%</div>
                <div class='kpi-lbl'>Target Bauran EBT (2025)</div>
            </div>
            <div class='kpi-card'>
                <div class='kpi-val'>690 Juta Ton</div>
                <div class='kpi-lbl'>Emisi CO2 Sektor Energi (2025)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        # 1. Bauran Energi Nasional (Pie Chart)
        labels = ['Batu Bara (Coal)', 'Minyak Bumi (Oil)', 'Gas Bumi (Gas)', 'EBT (Renewables)']
        values = [40.2, 30.1, 17.6, 12.1]
        fig_pie = px.pie(
            names=labels, 
            values=values, 
            color_discrete_sequence=px.colors.sequential.Emrld,
            title="Bauran Energi Primer Nasional (%)",
            hole=0.4
        )
        fig_pie.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e6edf3'
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
        # 2. Tren Konsumsi Listrik & Emisi CO2
        years = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
        electricity = [234.6, 243.0, 242.6, 257.9, 273.8, 285.2, 298.5, 312.0] # TWh
        emissions = [540, 580, 550, 590, 630, 650, 670, 690] # Juta Ton CO2
        
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(x=years, y=electricity, name='Konsumsi Listrik (TWh)', line=dict(color='#10b981', width=3)))
        fig_trend.add_trace(go.Scatter(x=years, y=emissions, name='Emisi CO2 (Juta Ton CO2e)', line=dict(color='#ef4444', width=3), yaxis='y2'))
        
        fig_trend.update_layout(
            title="Tren Konsumsi Listrik Nasional & Emisi CO2 Sektor Energi",
            xaxis=dict(title="Tahun"),
            yaxis=dict(title="Konsumsi Listrik (TWh)", titlefont=dict(color='#10b981'), tickfont=dict(color='#10b981')),
            yaxis2=dict(title="Emisi CO2 (Juta Ton CO2e)", titlefont=dict(color='#ef4444'), tickfont=dict(color='#ef4444'), anchor='x', overlaying='y', side='right'),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e6edf3',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        
    with col2:
        # 3. Kapasitas Pembangkit per Sumber (Bar Chart)
        sources = ['PLTU (Batu Bara)', 'PLTG/GU/MG (Gas)', 'PLTA (Air)', 'PLTP (Panas Bumi)', 'PLTD (Diesel)', 'PLTS/PLTB (EBT Lain)']
        capacity = [42.1, 21.3, 6.7, 2.4, 2.2, 1.8]
        fig_bar = px.bar(
            x=sources, 
            y=capacity,
            labels={'x': 'Jenis Pembangkit', 'y': 'Kapasitas (GW)'},
            color=capacity,
            color_continuous_scale=px.colors.sequential.Viridis,
            title="Kapasitas Terpasang Pembangkit Listrik Nasional (GW)"
        )
        fig_bar.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e6edf3'
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        
        # 4. Heatmap Sektoral vs Energi Sumber
        sectors = ['Industri', 'Transportasi', 'Rumah Tangga', 'Komersial']
        energy_types = ['Listrik', 'Bahan Bakar Minyak', 'Gas Alam', 'Batu Bara']
        consumption_matrix = [
            [45, 10, 15, 30], # Industri
            [5, 90, 5, 0],    # Transportasi
            [75, 5, 20, 0],   # Rumah Tangga
            [60, 10, 30, 0]   # Komersial
        ]
        fig_heatmap = px.imshow(
            consumption_matrix,
            x=energy_types,
            y=sectors,
            color_continuous_scale='Greens',
            title="Heatmap Intensitas Konsumsi Energi per Sektor (%)"
        )
        fig_heatmap.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e6edf3'
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
        
    st.divider()
    
    # 5. Peta Indonesia (Scatter Mapbox / Scattergeo)
    st.subheader("🗺️ Peta Lokasi & Potensi Infrastruktur Energi Utama")
    map_data = pd.DataFrame({
        'Nama': [
            'PLTS Terapung Cirata (Jawa Barat)', 'PLTB Sidrap (Sulawesi Selatan)', 'PLTB Tolo (Sulawesi Selatan)', 
            'PLTP Sarulla (Sumatera Utara)', 'PLTA Cirata (Jawa Barat)', 'PLTP Kamojang (Jawa Barat)', 
            'PLTU Paiton (Jawa Timur)', 'Muara Karang GHP (DKI Jakarta)', 'PLTS Kupang (NTT)'
        ],
        'lat': [-6.702, -3.985, -5.617, 2.012, -6.704, -7.125, -7.715, -6.115, -10.165],
        'lon': [107.362, 119.805, 119.789, 99.012, 107.364, 107.785, 113.708, 106.795, 123.605],
        'Kapasitas (MW)': [192, 75, 72, 330, 1008, 235, 4700, 5, 5],
        'Kategori': [
            'Surya (EBT)', 'Angin (EBT)', 'Angin (EBT)', 
            'Panas Bumi (EBT)', 'Air (EBT)', 'Panas Bumi (EBT)', 
            'Fosil (Batu Bara)', 'Hidrogen (EBT)', 'Surya (EBT)'
        ]
    })
    
    # Visualisasi Peta menggunakan Plotly Scattergeo yang disesuaikan untuk Indonesia
    fig_map = px.scatter_geo(
        map_data,
        lat="lat",
        lon="lon",
        hover_name="Nama",
        size="Kapasitas (MW)",
        color="Kategori",
        projection="mercator",
        color_discrete_map={
            'Surya (EBT)': '#f59e0b',
            'Angin (EBT)': '#3b82f6',
            'Panas Bumi (EBT)': '#ec4899',
            'Air (EBT)': '#10b981',
            'Fosil (Batu Bara)': '#ef4444',
            'Hidrogen (EBT)': '#14b8a6'
        },
        size_max=35,
        title="Peta Sebaran Pembangkit & Proyek Transisi Energi Utama di Indonesia"
    )
    
    fig_map.update_geos(
        center=dict(lon=118.0, lat=-2.0),
        lataxis_range=[-11, 6],
        lonaxis_range=[95, 141],
        visible=True,
        showcountries=True,
        showland=True,
        landcolor="#1f2937",
        showocean=True,
        oceancolor="#0f172a",
        showlakes=True,
        lakecolor="#0f172a"
    )
    
    fig_map.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e6edf3',
        geo=dict(bgcolor='rgba(0,0,0,0)')
    )
    st.plotly_chart(fig_map, use_container_width=True)

# ── TAB 3: Simulasi Panel Surya (Kalkulator) ──────────────────────────
with tab_solar:
    st.subheader("☀️ Kalkulator & Simulasi Investasi Panel Surya (Atap)")
    st.markdown(
        "Kalkulator ini mensimulasikan kebutuhan sistem PLTS Atap (On-Grid) berdasarkan "
        "rekening listrik bulanan, batasan kapasitas PLN, luas atap, dan faktor lokasi."
    )
    
    col_input, col_result = st.columns([1, 2])
    
    with col_input:
        st.markdown("### 🔧 Parameter Simulasi")
        
        tarif_options = {
            "R-1/900 VA (Subsidi) - Rp 1.352/kWh": 1352.0,
            "R-1/1300 VA (Non-Subsidi) - Rp 1.444,70/kWh": 1444.7,
            "R-1/2200 VA (Non-Subsidi) - Rp 1.444,70/kWh": 1444.7,
            "R-2/3500 VA (Non-Subsidi) - Rp 1.444,70/kWh": 1444.7,
            "R-3/6600 VA ke atas - Rp 1.699,53/kWh": 1699.53,
            "Bisnis / Komersial B-2 - Rp 1.444,70/kWh": 1444.7
        }
        
        selected_tarif = st.selectbox(
            "Golongan Daya & Tarif Listrik Rumah Anda:",
            options=list(tarif_options.keys())
        )
        tariff_val = tarif_options[selected_tarif]
        
        # Ekstrak daya sambungan (VA) untuk pembatasan PLTS (max 100% daya sambungan)
        connection_va = 2200.0 # default
        if "900" in selected_tarif:
            connection_va = 900.0
        elif "1300" in selected_tarif:
            connection_va = 1300.0
        elif "2200" in selected_tarif:
            connection_va = 2200.0
        elif "3500" in selected_tarif:
            connection_va = 3500.0
        elif "6600" in selected_tarif:
            connection_va = 6600.0
            
        bill_input = st.slider(
            "Rata-rata Tagihan Listrik Bulanan (Rp):",
            min_value=150000,
            max_value=5000000,
            value=800000,
            step=50000
        )
        
        roof_area = st.slider(
            "Luas Atap yang Tersedia (m²):",
            min_value=5,
            max_value=200,
            value=30,
            step=5
        )
        
        roof_orientation = st.radio(
            "Orientasi Atap (Arah Hadap):",
            options=["Utara / Selatan (Optimal)", "Timur / Barat (Efisiensi 90%)"]
        )
        
        orientation_factor = 1.0 if "Optimal" in roof_orientation else 0.9
        
    with col_result:
        # Kalkulasi
        monthly_kwh = bill_input / tariff_val
        daily_kwh = monthly_kwh / 30.0
        
        # Pembangkitan harian per kWp PLTS (rata-rata 3.5 jam penyinaran efektif di Indonesia)
        yield_per_kwp = 3.5 * orientation_factor
        
        # Rekomendasi kapasitas awal (kWp) untuk menutupi konsumsi harian
        raw_capacity = daily_kwh / yield_per_kwp
        
        # Batasan kapasitas PLN (max 100% dari daya sambungan)
        max_kwp_connection = connection_va / 1000.0
        
        # Batasan kapasitas dari luas atap (1 kWp membutuhkan ~7 m² luas atap)
        max_kwp_roof = roof_area / 7.0
        
        # Kapasitas yang direkomendasikan setelah mempertimbangkan batasan fisik & regulasi
        recommended_capacity = min(raw_capacity, max_kwp_connection, max_kwp_roof)
        # Pembulatan yang rasional
        recommended_capacity = max(0.5, round(recommended_capacity * 2) / 2)
        
        # Biaya Pemasangan rata-rata di Indonesia (Rp 14.000.000 per kWp)
        cost_per_kwp = 14000000.0
        total_investment = recommended_capacity * cost_per_kwp
        
        # Penghematan Energi & Tagihan Listrik (On-Grid net metering efisiensi 85% untuk pemakaian siang)
        solar_monthly_gen = recommended_capacity * yield_per_kwp * 30
        actual_solar_gen = min(solar_monthly_gen, monthly_kwh)
        
        monthly_savings = actual_solar_gen * tariff_val * 0.85
        annual_savings = monthly_savings * 12.0
        
        # Payback period (tahun)
        payback_period = total_investment / annual_savings if annual_savings > 0 else 0
        
        # Pengurangan emisi CO2 (0.85 kg CO2 per kWh di Indonesia)
        co2_reduction_kg = solar_monthly_gen * 12 * 0.85
        co2_reduction_tons = co2_reduction_kg / 1000.0
        
        # Jumlah modul panel surya (rata-rata 500 Wp per panel)
        num_panels = int(recommended_capacity * 1000 / 500)
        
        st.markdown("### 📊 Hasil Analisis Kelayakan")
        
        # Grid metrics
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                f"<div class='kpi-card'><div class='kpi-val'>{recommended_capacity:.2f} kWp</div>"
                f"<div class='kpi-lbl'>Kapasitas Rekomendasi</div></div>", 
                unsafe_allow_html=True
            )
        with m2:
            st.markdown(
                f"<div class='kpi-card'><div class='kpi-val'>Rp {total_investment:,.0f}</div>"
                f"<div class='kpi-lbl'>Estimasi Investasi</div></div>", 
                unsafe_allow_html=True
            )
        with m3:
            st.markdown(
                f"<div class='kpi-card'><div class='kpi-val'>{payback_period:.1f} Tahun</div>"
                f"<div class='kpi-lbl'>Payback Period (ROI)</div></div>", 
                unsafe_allow_html=True
            )
            
        st.markdown("#### Detail Manfaat & Spesifikasi Sistem")
        d1, d2 = st.columns(2)
        with d1:
            st.markdown(f"- **Jumlah Modul Panel**: {num_panels} Panel (tipe 500 Wp)")
            st.markdown(f"- **Kebutuhan Luas Atap**: {recommended_capacity * 7:.1f} m² (tersedia {roof_area} m²)")
            st.markdown(f"- **Batas Maksimum Regulasi PLN**: {max_kwp_connection:.1f} kWp")
        with d2:
            st.markdown(f"- **Estimasi Penghematan Tagihan**: **Rp {monthly_savings:,.0f}** / bulan")
            st.markdown(f"- **Penghematan Tahunan**: **Rp {annual_savings:,.0f}** / tahun")
            st.markdown(f"- **Reduksi Emisi Karbon**: **{co2_reduction_tons:.2f} Ton CO2e** / tahun")
            
        # Cumulative cash flow plot
        st.markdown("#### Grafik Proyeksi Kumulatif Arus Kas (Investasi vs Penghematan 25 Tahun)")
        years_proj = list(range(0, 26))
        cash_flow = []
        for y in years_proj:
            if y == 0:
                cash_flow.append(-total_investment)
            else:
                cash_flow.append(-total_investment + (y * annual_savings))
                
        fig_cf = go.Figure()
        fig_cf.add_trace(go.Scatter(
            x=years_proj, 
            y=cash_flow, 
            mode='lines+markers', 
            name='Net Cash Flow',
            line=dict(color='#10b981', width=3),
            marker=dict(size=6)
        ))
        # Draw breakeven line at y=0
        fig_cf.add_shape(
            type="line", x0=0, y0=0, x1=25, y1=0,
            line=dict(color="red", width=1.5, dash="dash")
        )
        
        fig_cf.update_layout(
            xaxis=dict(title="Tahun Ke-", tickmode='linear', tick0=0, dtick=2),
            yaxis=dict(title="Net Benefit (Rp)", tickformat=",.0f"),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e6edf3',
            margin=dict(l=40, r=40, t=20, b=40)
        )
        st.plotly_chart(fig_cf, use_container_width=True)

# ── TAB 4: Glosarium & FAQ Pintar ─────────────────────────────────────
with tab_glossary:
    st.subheader("📚 Glosarium Istilah Sektor Energi")
    glossary_search = st.text_input("🔍 Cari istilah (contoh: kWh, MW, Factor, Grid...):", value="")
    
    glossary_data = [
        {"term": "kWh (Kilowatt-hour)", "def": "Satuan energi listrik yang dikonsumsi, setara dengan daya 1.000 Watt yang digunakan selama 1 jam. Ini adalah satuan dasar yang digunakan PLN untuk menghitung tagihan listrik rumah tangga."},
        {"term": "MW (Megawatt) & GW (Gigawatt)", "def": "Satuan daya listrik skala besar. 1 MW = 1.000.000 Watt (atau 1.000 kW), sedangkan 1 GW = 1.000 MW = 1.000.000.000 Watt. Digunakan untuk menyatakan kapasitas terpasang pembangkit."},
        {"term": "Capacity Factor (Faktor Kapasitas)", "def": "Rasio antara energi listrik aktual yang dihasilkan oleh pembangkit dalam periode tertentu dibandingkan dengan output maksimum teoritis jika pembangkit beroperasi terus-menerus pada kapasitas penuhnya."},
        {"term": "Load Factor (Faktor Beban)", "def": "Rasio antara konsumsi listrik rata-rata dengan konsumsi puncak dalam rentang waktu tertentu. Menunjukkan efisiensi penggunaan jaringan listrik."},
        {"term": "Reserve Margin (Margin Cadangan)", "def": "Selisih antara total kapasitas pembangkit yang tersedia dengan beban puncak jaringan listrik. Berguna untuk memastikan keandalan pasokan listrik jika terjadi kerusakan pembangkit secara tiba-tiba."},
        {"term": "Grid (Jaringan Listrik)", "def": "Infrastruktur terintegrasi yang terdiri dari transmisi, distribusi, gardu induk, dan pusat kendali beban yang menghubungkan pembangkit listrik dengan konsumen akhir."},
        {"term": "Peak Load (Beban Puncak)", "def": "Kebutuhan listrik tertinggi pada sistem kelistrikan dalam kurun waktu tertentu (di Indonesia biasanya terjadi antara pukul 17.00 - 22.00 saat aktivitas rumah tangga meningkat)."},
        {"term": "Demand (Permintaan Energi)", "def": "Kebutuhan atau konsumsi energi listrik oleh pelanggan dalam sistem kelistrikan pada waktu tertentu."},
        {"term": "Base Load (Beban Dasar)", "def": "Tingkat kebutuhan minimum listrik yang harus selalu tersedia secara terus-menerus selama 24 jam. Pembangkit beban dasar biasanya adalah PLTU batubara atau PLTP panas bumi karena memiliki biaya operasional murah dan bisa beroperasi stabil tanpa terpengaruh cuaca."}
    ]
    
    # Filter glossary berdasarkan input pencarian
    filtered_glossary = [
        item for item in glossary_data 
        if glossary_search.lower() in item["term"].lower() or glossary_search.lower() in item["def"].lower()
    ]
    
    # Tampilkan dalam grid 3-kolom
    cols_per_row = 3
    for i in range(0, len(filtered_glossary), cols_per_row):
        cols = st.columns(cols_per_row)
        for j in range(cols_per_row):
            idx = i + j
            if idx < len(filtered_glossary):
                item = filtered_glossary[idx]
                with cols[j]:
                    st.markdown(
                        f"<div class='glossary-card'>"
                        f"<div class='glossary-term'>{item['term']}</div>"
                        f"<div style='font-size:0.9rem; color:#d1d5db;'>{item['def']}</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    
    st.divider()
    
    st.subheader("💡 FAQ Pintar - Pertanyaan yang Sering Diajukan")
    st.markdown("Klik tombol di bawah ini untuk langsung mengajukan pertanyaan ke chatbot EnergiQ:")
    
    faqs = [
        "Apa itu PLTS?",
        "Apa perbedaan arus AC dan DC?",
        "Mengapa listrik ditransmisikan menggunakan tegangan tinggi?",
        "Apa itu kapasitas terpasang pembangkit listrik?",
        "Bagaimana listrik diproduksi dan disalurkan ke rumah?",
        "Bagaimana mekanisme kerja Carbon Capture and Storage (CCS)?"
    ]
    
    # Render FAQ button
    def set_faq(q):
        st.session_state.faq_question = q
        st.toast(f"Pertanyaan ditambahkan: '{q}'")
        
    f_cols_per_row = 2
    for i in range(0, len(faqs), f_cols_per_row):
        cols = st.columns(f_cols_per_row)
        for j in range(f_cols_per_row):
            idx = i + j
            if idx < len(faqs):
                faq_q = faqs[idx]
                with cols[j]:
                    st.button(
                        f"❓ {faq_q}",
                        key=f"faq_{idx}",
                        use_container_width=True,
                        on_click=set_faq,
                        args=(faq_q,)
                    )
                    
    if "faq_question" in st.session_state and st.session_state.faq_question:
        st.info("💡 **Pertanyaan disalin!** Silakan buka kembali tab **💬 Chatbot AI & Asisten Dokumen** untuk melihat jawabannya.")
