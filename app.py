
import os
from io import StringIO
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import re

st.set_page_config(page_title='Cave Incidents & Risk Dashboard', layout='wide')
st.title('Cave Incidents & Risk Dashboard')

# Global style for larger fonts and a distinctive look
st.markdown('''
    <style>
    :root { --base-font-size: 17px; }
    html, body, [data-testid="stAppViewContainer"] { font-size: var(--base-font-size); }
    h1 { font-size: 2.2rem !important; }
    h2 { font-size: 1.6rem !important; }
    h3 { font-size: 1.3rem !important; }
    div[data-testid="stMetricValue"] { font-size: 1.6rem !important; }
    div[data-testid="stMetricDelta"] { font-size: 0.9rem !important; }
    div[data-testid="stDataFrame"] * { font-size: 16px !important; }
    .chip { display:inline-block; padding:6px 10px; margin:4px; border-radius:999px; background:#eef3ff; border:1px solid #ccd6ff; font-weight:600; }
    .arrow { display:inline-block; margin:4px; color:#6b7280; font-weight:700; }
    .note { background:#f5f7fa; border-left:4px solid #4f46e5; padding:10px 12px; border-radius:6px; }
    </style>
''', unsafe_allow_html=True)

@st.cache_data
def load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error('Failed to read ' + path + ': ' + str(e))
        return None

@st.cache_data
def preprocess_incidents(df):
    if df is None or df.shape[0] == 0:
        return df
    data = df.copy()
    # Dates and year
    if 'Date' in data.columns:
        data['Date_Parsed'] = pd.to_datetime(data['Date'], errors='coerce')
        data['Year'] = data['Date_Parsed'].dt.year
    # Clean strings
    for col in ['Outcome', 'Country', 'Cave_Name', 'Description_Raw']:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip()
    # Numeric coercion
    for col in ['Dead', 'Survivors', 'Dead_From_Desc', 'Survivors_From_Desc']:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')
    # Infer deaths from description text as a fallback
    death_re = re.compile(r"\b(died|drowne?d|asphyxia|fatal|killed|body (?:was )?found|remains were|recovered (?:his|her|the) body|retrieved.*body|found dead|death)\b", re.IGNORECASE)
    inferred = []
    desc_col = 'Description_Raw' if 'Description_Raw' in data.columns else None
    for i in range(data.shape[0]):
        if desc_col is None:
            inferred.append(0)
            continue
        txt = str(data.at[i, desc_col])
        inferred.append(1 if (txt and death_re.search(txt) is not None) else 0)
    data['Deaths_Inferred'] = inferred
    # Build corrected deaths using best available signal
    dead_reported = data['Dead'] if 'Dead' in data.columns else pd.Series(0, index=data.index)
    dead_from_desc = data['Dead_From_Desc'] if 'Dead_From_Desc' in data.columns else pd.Series(0, index=data.index)
    rep_series = pd.to_numeric(dead_reported, errors='coerce')
    from_desc_series = pd.to_numeric(dead_from_desc, errors='coerce')
    inferred_series = pd.to_numeric(data['Deaths_Inferred'], errors='coerce')
    data['Deaths_Corrected'] = pd.DataFrame({
        'rep': rep_series.fillna(0),
        'from_desc': from_desc_series.fillna(0),
        'inferred': inferred_series.fillna(0)
    }).max(axis=1)
    # Normalize outcome and fatal flag
    has_outcome = 'Outcome' in data.columns
    fatal_from_outcome = data['Outcome'].str.contains('fatal', case=False, na=False) if has_outcome else False
    data['Is_Fatal'] = (data['Deaths_Corrected'] > 0) | fatal_from_outcome
    return data

def sidebar_filters(base_df):
    st.sidebar.header('Filters')
    filt = {}
    # Country filter
    if base_df is not None and 'Country' in base_df.columns:
        countries = sorted([c for c in base_df['Country'].dropna().astype(str).unique()])
        selected_countries = st.sidebar.multiselect('Country', ['(All)'] + countries, default=['(All)'])
        if '(All)' in selected_countries or len(selected_countries) == 0:
            filt['country'] = None
        else:
            filt['country'] = set(selected_countries)
    else:
        filt['country'] = None
    # Outcome filter
    if base_df is not None and 'Outcome' in base_df.columns:
        outcomes = sorted([o for o in base_df['Outcome'].dropna().astype(str).unique()])
        selected_outcomes = st.sidebar.multiselect('Outcome', ['(All)'] + outcomes, default=['(All)'])
        if '(All)' in selected_outcomes or len(selected_outcomes) == 0:
            filt['outcome'] = None
        else:
            filt['outcome'] = set(selected_outcomes)
    else:
        filt['outcome'] = None
    # Year range
    if base_df is not None and 'Year' in base_df.columns and base_df['Year'].notna().any():
        year_min = int(np.nanmin(base_df['Year']))
        year_max = int(np.nanmax(base_df['Year']))
        sel = st.sidebar.slider('Year range', min_value=year_min, max_value=year_max, value=(year_min, year_max))
        filt['year_min'], filt['year_max'] = sel
    else:
        filt['year_min'], filt['year_max'] = None, None
    # Cave search
    filt['cave_query'] = st.sidebar.text_input('Search cave name (contains)', '')
    return filt

def apply_filters(df, filt):
    if df is None:
        return df
    data = df.copy()
    if filt.get('country') is not None and 'Country' in data.columns:
        data = data[data['Country'].isin(list(filt['country']))]
    if filt.get('outcome') is not None and 'Outcome' in data.columns:
        data = data[data['Outcome'].isin(list(filt['outcome']))]
    if filt.get('year_min') is not None and 'Year' in data.columns:
        data = data[(data['Year'] >= filt['year_min']) & (data['Year'] <= filt['year_max'])]
    if filt.get('cave_query'):
        q = filt['cave_query'].lower()
        if 'Cave_Name' in data.columns:
            data = data[data['Cave_Name'].astype(str).str.lower().str.contains(q, na=False)]
    return data

def style_chart(chart):
    return chart.configure_axis(
        labelFontSize=13,
        titleFontSize=14
    ).configure_legend(
        labelFontSize=12,
        titleFontSize=13
    ).configure_title(fontSize=16)

HAZARD_KEYWORDS = [
    'flash flood','flood','hypothermia','vertical','rope','abseil','fall','fell','stuck','trapped',
    'confined','tight','squeeze','foul air','asphyxia','bad air','rock fall','cave-in','collapse',
    'boulder','water','current','silt','visibility','diver','diving','scuba','guideline','line',
    'equipment failure','harness','jammed','foot jam','rescue','pulley','winch','shaft','pit','sumps',
    'drowned','drown','body','retrieved','recovered','oxygen','narcosis','panic','cold','storm'
]

STAGE_KEYWORDS = [
    'entered','descended','narrow','squeeze','rope','fell','flood','trapped','rescue','cave-in','asphyxia','recovered','died'
]

def tokenize_causes(cause_str):
    toks = []
    if pd.isna(cause_str):
        return toks
    for t in str(cause_str).split(','):
        t = t.strip().lower()
        if t:
            toks.append(t)
    return toks

def extract_description_tokens(text):
    tokens = []
    if not isinstance(text, str) or len(text) == 0:
        return tokens
    low = text.lower()
    # keyword hits
    for kw in HAZARD_KEYWORDS:
        if kw in low:
            tokens.append(kw)
    # ages
    m_age = re.findall(r"(\d{1,2})-year-old", low)
    for a in m_age:
        age = int(a)
        if age < 18:
            tokens.append('age<18')
        elif age >= 50:
            tokens.append('age>=50')
    # durations
    for num, unit in re.findall(r"(\d+)\s*(day|days|hour|hours)", low):
        n = int(num)
        u = unit
        if 'day' in u and n >= 1:
            tokens.append('duration>=1d')
        if 'hour' in u and n >= 24:
            tokens.append('duration>=24h')
    # roles
    for role, tag in [
        ('schoolboy','role:schoolboy'), ('student','role:student'), ('tourist','role:tourist'),
        ('guide','role:guide'), ('farmer','role:farmer'), ('speleologist','role:speleologist')
    ]:
        if role in low:
            tokens.append(tag)
    return tokens

@st.cache_data
def build_incident_tokens(df):
    if df is None or df.shape[0] == 0:
        return None
    data = df.copy()
    cause_seq = []
    token_sets = []
    stage_sequences = []
    for _, row in data.iterrows():
        causes = tokenize_causes(row.get('Cause(s)', ''))
        cause_seq.append(causes)
        desc_tokens = extract_description_tokens(row.get('Description_Raw', ''))
        token_set = set(causes) | set(desc_tokens)
        token_sets.append(sorted(list(token_set)))
        # Stage sequence ordered by occurrence in text
        text = str(row.get('Description_Raw', '')).lower()
        seq = []
        for sk in STAGE_KEYWORDS:
            idx = text.find(sk)
            if idx != -1:
                seq.append((idx, sk))
        seq = [s for _, s in sorted(seq, key=lambda x: x[0])]
        stage_sequences.append(seq)
    data['cause_sequence'] = cause_seq
    data['token_set'] = token_sets
    data['stage_sequence'] = stage_sequences
    return data

def compute_token_stats(data):
    # Returns per-token counts and odds ratios for fatality
    if data is None or data.shape[0] == 0:
        return pd.DataFrame()
    base_fatal = int(data['Is_Fatal'].sum())
    base_nonfatal = int(data.shape[0] - base_fatal)
    rows = []
    for tokens in data['token_set']:
        pass
    # Flatten token presence
    all_tokens = {}
    for tokens, is_fatal in zip(data['token_set'], data['Is_Fatal']):
        for t in tokens:
            if t not in all_tokens:
                all_tokens[t] = {'n':0, 'fatals':0}
            all_tokens[t]['n'] += 1
            if is_fatal:
                all_tokens[t]['fatals'] += 1
    out = []
    for t, stats in all_tokens.items():
        n = stats['n']
        f = stats['fatals']
        nf = n - f
        # Laplace smoothing
        odds_t = (f + 0.5) / (nf + 0.5)
        odds_base = (base_fatal + 0.5) / (base_nonfatal + 0.5)
        oratio = odds_t / odds_base
        out.append({'token': t, 'count': n, 'fatals': f, 'fatal_rate': f / n if n > 0 else 0.0, 'odds_ratio': oratio})
    out_df = pd.DataFrame(out).sort_values(['odds_ratio','count'], ascending=[False,False])
    return out_df

def compute_pair_stats(data, top_k=30):
    if data is None or data.shape[0] == 0:
        return pd.DataFrame()
    tok_stats = compute_token_stats(data)
    if tok_stats.empty:
        return tok_stats
    keep = set(tok_stats.sort_values('count', ascending=False)['token'].head(top_k).tolist())
    base_fatal = int(data['Is_Fatal'].sum())
    base_nonfatal = int(data.shape[0] - base_fatal)
    pair_counts = {}
    for tokens, is_fatal in zip(data['token_set'], data['Is_Fatal']):
        toks = [t for t in tokens if t in keep]
        toks = sorted(set(toks))
        for i in range(len(toks)):
            for j in range(i+1, len(toks)):
                p = (toks[i], toks[j])
                if p not in pair_counts:
                    pair_counts[p] = {'n':0, 'fatals':0}
                pair_counts[p]['n'] += 1
                if is_fatal:
                    pair_counts[p]['fatals'] += 1
    out = []
    for (a,b), stats in pair_counts.items():
        n = stats['n']
        f = stats['fatals']
        nf = n - f
        odds_p = (f + 0.5) / (nf + 0.5)
        odds_base = (base_fatal + 0.5) / (base_nonfatal + 0.5)
        oratio = odds_p / odds_base
        out.append({'token_a': a, 'token_b': b, 'count': n, 'fatals': f, 'fatal_rate': f / n if n>0 else 0.0, 'odds_ratio': oratio})
    out_df = pd.DataFrame(out).sort_values(['odds_ratio','count'], ascending=[False,False])
    return out_df

def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

# Load data files if present
incidents_raw = load_csv('cave-incident-dataset.csv')
ml_risk_raw = load_csv('cave_risk_ml.csv')
cri_raw = load_csv('cave_risk_index.csv')

incidents_df = preprocess_incidents(incidents_raw)
ml_df = preprocess_incidents(ml_risk_raw)

# Sidebar: allow file uploads to override
with st.sidebar.expander('Upload your own files (optional)'):
    up_inc = st.file_uploader('Incidents CSV', type=['csv'], key='up_inc')
    up_ml = st.file_uploader('ML Risk CSV', type=['csv'], key='up_ml')
    up_cri = st.file_uploader('CRI CSV', type=['csv'], key='up_cri')
    up_chains = st.file_uploader('Cause Chains CSV', type=['csv'], key='up_chains')
if up_inc is not None:
    incidents_df = preprocess_incidents(pd.read_csv(up_inc))
if up_ml is not None:
    ml_df = preprocess_incidents(pd.read_csv(up_ml))
if up_cri is not None:
    cri_raw = pd.read_csv(up_cri)
if up_chains is not None:
    pass

# Build filters based on incidents if available, otherwise ML file
base_for_filters = incidents_df if incidents_df is not None else ml_df
filters = sidebar_filters(base_for_filters if base_for_filters is not None else pd.DataFrame())

# Apply filters to both datasets (when columns exist)
incidents_f = apply_filters(incidents_df, filters) if incidents_df is not None else None
ml_f = apply_filters(ml_df, filters) if ml_df is not None else None

# Top-level tabs
tab_overview, tab_explorer, tab_chains, tab_narrative, tab_risks, tab_simulator, tab_about = st.tabs(['Overview', 'Explorer', 'Cause Chains', 'Narrative Insights', 'Risks', 'Simulator', 'About'])

with tab_overview:
    with st.expander('New here? Quick guide'):
        st.markdown('\n'.join([
            '- Use the left sidebar to filter by country, outcome, year, or search a cave name.',
            '- Overview shows key stats, time trends, countries, and causes.',
            '- Explorer lists the incidents (you can download filtered rows).',
            '- Cause Chains reveals common sequences of contributing causes by cave.',
            '- Risks shows ML incident scores or the simple CRI by cave.',
            '- Simulator estimates scenario risk from causes and conditions.'
        ]))
    col_a, col_b, col_c, col_d = st.columns(4)
    if base_for_filters is None or (incidents_f is None and ml_f is None):
        st.info('Place your CSVs next to the app or upload them in the sidebar.')
    else:
        # KPI metrics from incidents if available, else from ML
        src = incidents_f if incidents_f is not None else ml_f
        total_incidents = int(src.shape[0])
        total_fatal = int(src['Is_Fatal'].sum()) if 'Is_Fatal' in src.columns else 0
        fatal_rate = (total_fatal / total_incidents) if total_incidents > 0 else 0.0
        unique_caves = int(src['Cave_Name'].nunique()) if 'Cave_Name' in src.columns else 0
        with col_a:
            st.metric('Incidents', f'{total_incidents:,}')
        with col_b:
            st.metric('Fatal incidents', f'{total_fatal:,}')
        with col_c:
            st.metric('Fatality rate', f'{fatal_rate*100:.1f}%')
        with col_d:
            st.metric('Unique caves', f'{unique_caves:,}')
        st.markdown('---')
        sub1, sub2 = st.columns([3,2])
        with sub1:
            st.subheader('Incidents over time')
            if src is not None and 'Year' in src.columns and src['Year'].notna().any():
                ts = src.groupby('Year').agg(Incidents=('Year','count'), Fatals=('Is_Fatal','sum')).reset_index()
                ts_m = ts.melt('Year', var_name='Type', value_name='Count')
                chart = alt.Chart(ts_m).mark_line(point=True).encode(
                    x=alt.X('Year:O', title='Year'),
                    y=alt.Y('Count:Q'),
                    color='Type:N',
                    tooltip=['Year','Type','Count']
                ).properties(height=360)
                st.altair_chart(style_chart(chart), use_container_width=True)
            else:
                st.info('No year information available to plot.')
        with sub2:
            st.subheader('Top countries')
            if src is not None and 'Country' in src.columns:
                top_c = src.groupby('Country').size().reset_index(name='Incidents').sort_values('Incidents', ascending=False).head(10)
                bar = alt.Chart(top_c).mark_bar().encode(
                    x=alt.X('Incidents:Q'),
                    y=alt.Y('Country:N', sort='-x'),
                    tooltip=['Country','Incidents']
                ).properties(height=360)
                st.altair_chart(style_chart(bar), use_container_width=True)
            else:
                st.info('Country column not found.')

        st.subheader('Top causes')
        if src is not None and 'Cause(s)' in src.columns:
            causes = src['Cause(s)'].astype(str).str.split(',').explode().str.strip()
            causes = causes[causes != '']
            top_causes = causes.value_counts().reset_index()
            top_causes.columns = ['Cause','Count']
            top_causes = top_causes.head(20)
            cause_bar = alt.Chart(top_causes).mark_bar().encode(
                x=alt.X('Count:Q'),
                y=alt.Y('Cause:N', sort='-x'),
                tooltip=['Cause','Count']
            ).properties(height=500)
            st.altair_chart(style_chart(cause_bar), use_container_width=True)
        else:
            st.info('No causes to display.')

with tab_explorer:
    st.subheader('Incidents explorer')
    if incidents_f is None:
        st.info('Incidents CSV not found. Provide `cave-incident-dataset.csv` or upload in the sidebar.')
    else:
        cols_default = [c for c in ['Date','Country','Cave_Name','Outcome','Cause(s)','Survivors','Dead','Deaths_Corrected','Description_Raw'] if c in incidents_f.columns]
        st.dataframe(incidents_f[cols_default] if len(cols_default)>0 else incidents_f, use_container_width=True, height=480)
        csv_buf = StringIO()
        (incidents_f[cols_default] if len(cols_default)>0 else incidents_f).to_csv(csv_buf, index=False)
        st.download_button('Download filtered incidents CSV', data=csv_buf.getvalue(), file_name='incidents_filtered.csv', mime='text/csv')

with tab_narrative:
    st.subheader('Narrative-driven insights (from Description_Raw)')
    if incidents_f is None:
        st.info('Provide `cave-incident-dataset.csv`.')
    else:
        tok_df = build_incident_tokens(incidents_f)
        if tok_df is None or tok_df.shape[0] == 0:
            st.info('No incidents available after filtering.')
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown('Top hazard tokens by fatality odds ratio')
                tok_stats = compute_token_stats(tok_df)
                if tok_stats.empty:
                    st.info('No tokens extracted.')
                else:
                    st.dataframe(tok_stats.head(30), height=420, use_container_width=True)
            with col2:
                st.markdown('High-risk token pairs (combinations)')
                pair_stats = compute_pair_stats(tok_df, top_k=30)
                if pair_stats.empty:
                    st.info('No pairs available.')
                else:
                    st.dataframe(pair_stats.head(30), height=420, use_container_width=True)

            st.markdown('---')
            st.subheader('Similar incidents')
            # Let user pick a reference incident
            if 'Description_Raw' in tok_df.columns:
                ref_idx = st.number_input('Reference row index (0-based)', min_value=0, max_value=int(tok_df.shape[0]-1), value=0)
                ref_tokens = tok_df.iloc[int(ref_idx)]['token_set']
                sims = []
                for i, row in tok_df.iterrows():
                    if i == int(ref_idx):
                        continue
                    sims.append((i, jaccard(ref_tokens, row['token_set']), bool(row['Is_Fatal'])))
                sims = sorted(sims, key=lambda x: x[1], reverse=True)[:30]
                sim_df = pd.DataFrame(sims, columns=['row','similarity','is_fatal'])
                st.dataframe(sim_df, height=320, use_container_width=True)
            st.caption('Tokens are derived from causes and narrative keywords (age, duration, hazards). Similarity uses Jaccard over token sets.')

with tab_chains:
    st.subheader('Cause chains (most common sequences)')
    if incidents_df is None or 'Cause(s)' not in incidents_df.columns or 'Cave_Name' not in incidents_df.columns:
        st.info('Provide `cave-incident-dataset.csv` to enable cause chains.')
    else:
        work = incidents_df.copy()
        if filters.get('country') is not None and 'Country' in work.columns:
            work = work[work['Country'].isin(list(filters['country']))]
        caves = sorted(work['Cave_Name'].dropna().astype(str).unique().tolist())
        cave_sel = st.selectbox('Select cave', options=['(All caves)'] + caves)

        def build_transitions(df_slice):
            # Generate bigram transitions from comma-separated causes per row
            pairs = []
            tokens_all = []
            for txt in df_slice['Cause(s)'].astype(str).tolist():
                toks = [t.strip() for t in txt.split(',') if t.strip()]
                tokens_all.extend(toks)
                for i in range(len(toks)-1):
                    pairs.append((toks[i], toks[i+1]))
            pair_df = pd.DataFrame(pairs, columns=['from','to']) if len(pairs) else pd.DataFrame(columns=['from','to'])
            freq_tokens = pd.Series(tokens_all).value_counts() if len(tokens_all) else pd.Series(dtype=int)
            return pair_df, freq_tokens

        if cave_sel == '(All caves)':
            df_slice = work
        else:
            df_slice = work[work['Cave_Name'].astype(str) == cave_sel]
        pairs_df, token_freq = build_transitions(df_slice)

        # Build a simple greedy chain from the most frequent token
        chain = []
        if not token_freq.empty:
            current = token_freq.index[0]
            used = set()
            chain.append(current)
            used.add(current)
            for _ in range(6):
                nexts = pairs_df[pairs_df['from'] == current]['to'].value_counts()
                nexts = nexts[[n for n in nexts.index if n not in used]] if not nexts.empty else nexts
                if nexts.empty:
                    break
                nxt = nexts.index[0]
                chain.append(nxt)
                used.add(nxt)
                current = nxt

        # Render chain nicely
        if len(chain) == 0:
            st.info('Not enough cause data to build a chain.')
        else:
            html = ''
            for i, token in enumerate(chain):
                html += f'<span class="chip">{token}</span>'
                if i < len(chain) - 1:
                    html += '<span class="arrow">→</span>'
            st.markdown(html, unsafe_allow_html=True)
            st.caption('Most common sequence derived from incident cause tokens.')

        # Show top transitions as a chart
        if not pairs_df.empty:
            top_pairs = pairs_df.value_counts().reset_index(name='count').rename(columns={'from':'From','to':'To'}).head(20)
            top_pairs['edge'] = top_pairs['From'] + ' → ' + top_pairs['To']
            chart = alt.Chart(top_pairs).mark_bar().encode(
                x=alt.X('count:Q', title='Count'),
                y=alt.Y('edge:N', sort='-x', title='Transition'),
                tooltip=['From','To','count']
            ).properties(height=500)
            st.altair_chart(style_chart(chart), use_container_width=True)

with tab_risks:
    st.markdown('How to read: ML is a model-derived score per incident; CRI is a simple per-cave index from historical fatality rates.', help='ML: score per incident (leaderboard). CRI: per-cave index from incident counts and fatality rates.')
    metric_choice = st.radio('Metric', ['ML Risk', 'CRI'], horizontal=True)
    col_l, col_r = st.columns([3,2])
    if metric_choice == 'ML Risk':
        with col_l:
            st.subheader('ML leaderboard (incidents)')
            if ml_f is None or 'ML_Risk_Score' not in ml_f.columns:
                st.info('ML Risk CSV not found or missing ML_Risk_Score. Provide `cave_risk_ml.csv`.')
            else:
                view = ml_f.copy()
                show_cols = [c for c in ['Date','Country','Cave_Name','Outcome','Cause(s)','ML_Risk_Score'] if c in view.columns]
                st.dataframe(view.sort_values('ML_Risk_Score', ascending=False)[show_cols].head(50), use_container_width=True, height=480)
        with col_r:
            with st.expander('Feature importance (optional image)'):
                st.caption('Feature importance shows which variables most influenced the ML model. Optional image file: ml_risk_feature_importance.png')
                if os.path.exists('ml_risk_feature_importance.png'):
                    st.image('ml_risk_feature_importance.png', use_column_width=True)
    else:
        st.subheader('CRI leaderboard (per cave)')
        if cri_raw is None or 'Cave_Name' not in cri_raw.columns or 'CRI' not in cri_raw.columns:
            st.info('CRI CSV not found or missing required columns (`Cave_Name`, `CRI`).')
        else:
            table = cri_raw.copy()
            st.dataframe(table.sort_values('CRI', ascending=False).reset_index(drop=True), use_container_width=True, height=580)

    st.markdown('---')
    with st.expander('Optional: Compare ML vs CRI (aggregated per cave)'):
        if ml_df is None or 'Cave_Name' not in ml_df.columns or 'ML_Risk_Score' not in ml_df.columns:
            st.info('ML data unavailable for comparison.')
        elif cri_raw is None or 'Cave_Name' not in cri_raw.columns or 'CRI' not in cri_raw.columns:
            st.info('CRI CSV not found or missing required columns (`Cave_Name`, `CRI`).')
        else:
            ml_by_cave = ml_df.copy()
            if filters.get('country') is not None and 'Country' in ml_by_cave.columns:
                ml_by_cave = ml_by_cave[ml_by_cave['Country'].isin(list(filters['country']))]
            agg = ml_by_cave.groupby('Cave_Name', as_index=False)['ML_Risk_Score'].mean()
            merged = pd.merge(agg, cri_raw[['Cave_Name','CRI']], on='Cave_Name', how='inner')
            merged['ML_Risk_Score'] = pd.to_numeric(merged['ML_Risk_Score'], errors='coerce')
            merged['CRI'] = pd.to_numeric(merged['CRI'], errors='coerce')
            merged = merged.dropna(subset=['ML_Risk_Score','CRI'])
            if merged.shape[0] == 0:
                st.warning('No overlapping caves between ML and CRI after filtering.')
            else:
                corr = merged['ML_Risk_Score'].corr(merged['CRI'])
                st.metric('Pearson r', f'{corr:.3f}')
                scatter = alt.Chart(merged).mark_circle(size=64).encode(
                    x=alt.X('CRI:Q', title='CRI (index)'),
                    y=alt.Y('ML_Risk_Score:Q', title='ML Risk (mean per cave)'),
                    tooltip=['Cave_Name','CRI','ML_Risk_Score']
                ).properties(height=420)
                st.altair_chart(style_chart(scatter), use_container_width=True)

                merged['rank_ml'] = merged['ML_Risk_Score'].rank(ascending=False, method='min')
                merged['rank_cri'] = merged['CRI'].rank(ascending=False, method='min')
                merged['rank_shift'] = merged['rank_cri'] - merged['rank_ml']
                rank_table = merged.sort_values('rank_shift', key=lambda s: s.abs(), ascending=False)[['Cave_Name','ML_Risk_Score','CRI','rank_ml','rank_cri','rank_shift']]
                st.dataframe(rank_table.head(50), use_container_width=True, height=420)

                dl_buf = StringIO()
                rank_table.to_csv(dl_buf, index=False)
                st.download_button('Download rank-shift CSV', data=dl_buf.getvalue(), file_name='rank_shift.csv', mime='text/csv')

with tab_simulator:
    st.subheader('Survival/Risk simulator')
    if incidents_df is None or 'Cause(s)' not in incidents_df.columns:
        st.info('Provide `cave-incident-dataset.csv` to enable the simulator.')
    else:
        sim_df = incidents_df.copy()
        # Build per-cause fatality baseline using corrected deaths
        sim_df['Deaths_Corrected'] = pd.to_numeric(sim_df.get('Deaths_Corrected', 0), errors='coerce').fillna(0)
        exploded = sim_df.assign(CauseToken=sim_df['Cause(s)'].astype(str).str.split(',')).explode('CauseToken')
        exploded['CauseToken'] = exploded['CauseToken'].astype(str).str.strip()
        exploded = exploded[exploded['CauseToken'] != '']
        cause_stats = exploded.groupby('CauseToken').agg(
            n=('CauseToken','count'),
            fatals=('Deaths_Corrected', lambda s: (s > 0).sum())
        ).reset_index()
        cause_stats['fatal_rate'] = cause_stats.apply(lambda r: (r['fatals']/r['n']) if r['n']>0 else 0.0, axis=1)
        top_causes = cause_stats.sort_values('n', ascending=False)['CauseToken'].head(30).tolist()
        sel_causes = st.multiselect('Select contributing causes', options=top_causes, default=top_causes[:2])

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            exp = st.select_slider('Experience', options=['Novice','Intermediate','Expert'], value='Intermediate')
            solo = st.checkbox('Solo', value=False)
        with col_b:
            flood = st.select_slider('Flood risk', options=['None','Low','High'], value='Low')
            vertical = st.select_slider('Vertical exposure', options=['None','Low','High'], value='Low')
        with col_c:
            diving = st.checkbox('Diving activity', value=False)
            group_size = st.slider('Group size', min_value=1, max_value=10, value=3)

        # Combine base probabilities
        base_ps = []
        for c in sel_causes:
            row = cause_stats[cause_stats['CauseToken'] == c]
            p = float(row['fatal_rate'].iloc[0]) if row.shape[0] else 0.0
            base_ps.append(max(0.001, min(0.99, p)))
        base_combined = 1.0
        for p in base_ps:
            base_combined *= (1.0 - p)
        base_combined = 1.0 - base_combined

        # Modifiers
        modifier = 1.0
        if exp == 'Novice':
            modifier *= 1.20
        elif exp == 'Expert':
            modifier *= 0.85
        if solo:
            modifier *= 1.10
        if group_size >= 6:
            modifier *= 0.95
        if flood == 'Low':
            modifier *= 1.10
        elif flood == 'High':
            modifier *= 1.25
        if vertical == 'Low':
            modifier *= 1.08
        elif vertical == 'High':
            modifier *= 1.15
        if diving:
            modifier *= 1.20

        risk = max(0.0, min(0.99, base_combined * modifier))
        st.metric('Estimated fatality probability for this scenario', f'{risk*100:.1f}%')

        with st.expander('Details'):
            st.write('Base per-cause fatal rates are computed from the dataset (Deaths_Corrected / incidents for that cause). Multiple causes are combined as 1 - Π(1 - pᵢ). Modifiers approximate environmental impact.')
            st.write('Selected causes and base fatal rates:')
            if len(sel_causes) > 0:
                view = cause_stats[cause_stats['CauseToken'].isin(sel_causes)][['CauseToken','n','fatals','fatal_rate']]
                st.dataframe(view.reset_index(drop=True))
            st.caption('This is a heuristic calculator for exploration; not a certified safety tool.')

with tab_about:
    st.write('Explore historical cave incidents, analyze causes, and review risk metrics.')
    st.markdown('- Data files used (auto-loaded if present, can be uploaded via sidebar):')
    st.code('\n'.join([
        'cave-incident-dataset.csv  # incidents with text descriptions',
        'cave_risk_ml.csv          # incidents with model scores',
        'cave_risk_index.csv       # per-cave CRI summary',
    ]))
    st.write('Notes:')
    st.markdown('- Death counts are corrected using reported values, description-derived counts, and text inference.\n- Simulator provides heuristic estimates from per-cause fatal rates plus modifiers.\n- Future: map views, richer models, and scenario libraries.')

st.caption('Built with Streamlit. Data-driven prototype for exploration, not safety advice.')
