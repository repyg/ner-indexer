
import docx
import io

def read_uploaded_file(uploaded_file):
    """Распознает формат загруженного файла и разбивает его на абзацы."""
    if uploaded_file.name.endswith('.txt'):
        text = uploaded_file.getvalue().decode("utf-8")
        paragraphs = text.split('\n')
    elif uploaded_file.name.endswith('.docx'):
        doc = docx.Document(io.BytesIO(uploaded_file.getvalue()))
        paragraphs = [p.text for p in doc.paragraphs]
    else:
        return []
    
    # Возвращаем только непустые абзацы (длиной больше 5 символов)
    return [p.strip() for p in paragraphs if len(p.strip()) > 5]