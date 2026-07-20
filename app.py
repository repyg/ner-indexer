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

# --- НАСТРОЙКА ИНТЕРФЕЙСА ---
st.set_page_config(page_title="NER Указатель", layout="wide")

# кэшируем загрузку ИИ-моделей
@st.cache_resource
def load_models():
    return init_natasha()

segmenter, ner_tagger = load_models()

st.title("Составитель именного указателя")
st.markdown("Загрузите текст (TXT или DOCX), и программа автоматически найдет все имена и места, склеит падежи и укажет, в каких абзацах они упоминаются.")

# зона загрузки файла
uploaded_file = st.file_uploader("Загрузите ваш файл (.txt или .docx)", type=["txt", "docx"])

if uploaded_file is not None:
    st.success("Файл успешно загружен!")
    
    if st.button("Начать анализ", type="primary"):
        # 1 читаем файл (через file_reader.py)
        paragraphs = read_uploaded_file(uploaded_file)
        st.info(f"Найдено содержательных абзацев: {len(paragraphs)}")
        
        raw_persons = defaultdict(list)
        raw_locations = defaultdict(list)
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        total = len(paragraphs)
        
        # 2 извлекаем сущности (используем nlp_engine.py)
        for i, text in enumerate(paragraphs):
            if i % 10 == 0 or i == total - 1:
                progress_bar.progress((i + 1) / total)
                status_text.text(f"Обработка абзаца {i + 1} из {total}...")
                
            doc = Doc(text)
            doc.segment(segmenter)
            doc.tag_ner(ner_tagger)
            
            for span in doc.spans:
                original_text = span.text
                if len(original_text) <= 2 or any(char.isdigit() for char in original_text):
                    continue
                
                cleaned_entity = clean_entity(original_text)
                if is_stop_word(cleaned_entity):
                    continue
                    
                if span.type == 'PER':
                    raw_persons[cleaned_entity].append(i + 1)
                elif span.type == 'LOC':
                    raw_locations[cleaned_entity].append(i + 1)
                    
        status_text.text("Склейка падежей и дубликатов...")
        
        # 3 умная склейка (через nlp_engine.py)
        final_persons = merge_entities_with_indices(raw_persons)
        final_locations = merge_entities_with_indices(raw_locations)
        
        progress_bar.empty()
        status_text.success("Анализ завершен!")
        
        # 4 формирование таблицы и вывод на экран
        def build_df(entities_dict, entity_type):
            data = []
            for name, indices in entities_dict.items():
                data.append({
                    "Сущность": name,
                    "Тип": entity_type,
                    "Упоминаний": len(indices),
                    "Номера абзацев": ", ".join(map(str, indices))
                })
            return data

        data_per = build_df(final_persons, "Персона (PER)")
        data_loc = build_df(final_locations, "Локация (LOC)")
        
        final_data = data_per + data_loc
        df = pd.DataFrame(final_data).sort_values(by="Упоминаний", ascending=False).reset_index(drop=True)
        
        st.subheader("Результат (Именной указатель)")
        st.dataframe(df, use_container_width=True)
        
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Скачать результат (CSV для Excel)",
            data=csv,
            file_name="index_result.csv",
            mime="text/csv",
        )