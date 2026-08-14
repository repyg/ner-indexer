# app.py
import streamlit as st
import pandas as pd
from collections import defaultdict
from natasha import Doc

from file_reader import read_uploaded_file
from nlp_engine import (
    init_natasha, 
    clean_entity, 
    is_stop_word, 
    merge_entities_with_indices
)

st.set_page_config(page_title="NER Указатель", layout="wide")

@st.cache_resource
def load_models():
    return init_natasha()

segmenter, ner_tagger = load_models()

st.title("Составитель именного указателя (PDF/TXT/DOCX)")
st.markdown("Загрузите текст, укажите сдвиг нумерации, и программа создаст готовый индекс.")

# Настройки перед запуском
col1, col2 = st.columns([2, 1])

with col1:
    uploaded_file = st.file_uploader("Загрузите ваш файл", type=["txt", "docx", "pdf"])

with col2:
    page_offset = st.number_input(
        "Сдвиг нумерации", 
        min_value=0, 
        value=0, 
        step=1,
        help="Например: если сам текст начинается на 11-й странице PDF (после обложки и оглавления), введите 10. Страницы с 1 по 10 будут проигнорированы, а 11-я страница станет 1-й."
    )

if uploaded_file is not None:
    st.success("Файл успешно загружен!")
    
    if st.button("Начать анализ", type="primary"):
        # Читаем файл (теперь получаем кортежи: [(исходный_номер, текст), ...])
        blocks = read_uploaded_file(uploaded_file)
        st.info(f"Найдено фрагментов текста (страниц/абзацев) для анализа: {len(blocks)}")
        
        total = len(blocks)
        if total == 0:
            st.warning("Файл пуст или не содержит текста для анализа.")
            st.stop()

        raw_persons = defaultdict(list)
        raw_locations = defaultdict(list)
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, (original_idx, text) in enumerate(blocks):
            if i % 5 == 0 or i == total - 1:
                progress_bar.progress((i + 1) / total)
                status_text.text(f"Обработка фрагмента {i + 1} из {total}...")
                
            # --- ЛОГИКА СДВИГА СТРАНИЦ ---
            display_idx = original_idx - page_offset
            
            # Если страница оказалась <= 0 (это оглавление/обложка) или текста нет - пропускаем
            if display_idx <= 0 or len(text) < 5:
                continue
                
            doc = Doc(text)
            doc.segment(segmenter)
            doc.tag_ner(ner_tagger)
            
            for span in doc.spans:
                original_text = span.text
                if len(original_text) <= 2 or any(char.isdigit() for char in original_text):
                    continue
                
                cleaned_entity = clean_entity(original_text)
                if not cleaned_entity or is_stop_word(cleaned_entity):
                    continue
                    
                # Сохраняем ВЫЧИСЛЕННЫЙ НОМЕР СТРАНИЦЫ
                if span.type == 'PER':
                    raw_persons[cleaned_entity].append(display_idx)
                elif span.type == 'LOC':
                    raw_locations[cleaned_entity].append(display_idx)
                    
        status_text.text("Склейка падежей и дубликатов...")
        
        final_persons = merge_entities_with_indices(raw_persons)
        final_locations = merge_entities_with_indices(raw_locations)
        
        progress_bar.empty()
        status_text.success("Анализ завершен!")
        
        # Формирование таблицы
        def build_df(entities_dict, entity_type):
            data = []
            for name, indices in entities_dict.items():
                data.append({
                    "Сущность": name,
                    "Тип": entity_type,
                    "Упоминаний": len(indices),
                    "Номера (страницы/абзацы)": ", ".join(map(str, indices))
                })
            return data

        data_per = build_df(final_persons, "Персона (PER)")
        data_loc = build_df(final_locations, "Локация (LOC)")
        
        final_data = data_per + data_loc
        if final_data:
            df = pd.DataFrame(final_data).sort_values(by="Упоминаний", ascending=False).reset_index(drop=True)
        else:
            df = pd.DataFrame(columns=["Сущность", "Тип", "Упоминаний", "Номера (страницы/абзацы)"])
        
        st.subheader("Результат (Именной указатель)")
        st.dataframe(df, use_container_width=True)
        
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Скачать результат (CSV для Excel)",
            data=csv,
            file_name="index_result.csv",
            mime="text/csv",
        )