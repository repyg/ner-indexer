import docx
import io
import fitz  # PyMuPDF

def read_uploaded_file(uploaded_file):
    """
    Возвращает список кортежей: [(исходный_номер, текст), ...]
    Для TXT/DOCX исходный номер = номер абзаца.
    Для PDF исходный номер = физический номер страницы PDF.
    """
    result = []
    
    if uploaded_file.name.endswith('.txt'):
        text = uploaded_file.getvalue().decode("utf-8")
        paragraphs = text.split('\n')
        idx = 1
        for p in paragraphs:
            cleaned = p.strip()
            if len(cleaned) > 5:
                result.append((idx, cleaned))
            idx += 1
            
    elif uploaded_file.name.endswith('.docx'):
        doc = docx.Document(io.BytesIO(uploaded_file.getvalue()))
        idx = 1
        for p in doc.paragraphs:
            cleaned = p.text.strip()
            if len(cleaned) > 5:
                result.append((idx, cleaned))
            idx += 1
            
    elif uploaded_file.name.endswith('.pdf'):
        pdf_bytes = uploaded_file.getvalue()
        # Открываем PDF из оперативной памяти
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page_num in range(len(doc)):
            # get_text вытаскивает весь текст со страницы
            text = doc.load_page(page_num).get_text("text")
            # Убираем переносы строк для лучшей работы нейросети
            cleaned = text.replace('\n', ' ').strip()
            # Физическая страница PDF начинается с 0, поэтому +1
            result.append((page_num + 1, cleaned))
            
    return result