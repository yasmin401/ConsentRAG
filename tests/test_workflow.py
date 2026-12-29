from pathlib import Path
import pytest
from src.rag import load_pdf, build_graph, Grade, GroundedAnswer

def test_missing_pdf():
    with pytest.raises(ValueError, match='not found'): load_pdf('missing.pdf')

def test_sample():
    pages=load_pdf('data/sample.pdf')
    assert len(pages)==3 and pages[0]['page']==1

def test_mixed_pdf_ocr(tmp_path):
    import pymupdf
    from src.rag import Config, make_chunks

    path = tmp_path / 'mixed.pdf'
    with pymupdf.open('data/sample.pdf') as source, pymupdf.open() as pdf:
        pdf.insert_pdf(source, from_page=0, to_page=0)
        pdf.new_page()
        raster = source[1].get_pixmap(dpi=200)
        scan = pdf.new_page(width=source[1].rect.width, height=source[1].rect.height)
        scan.insert_image(scan.rect, pixmap=raster)
        pdf.save(path)

    native = load_pdf(path, ocr_language=None)
    assert native == load_pdf('data/sample.pdf')[:1]
    pages = load_pdf(path)
    assert pages[0] == native[0]
    assert [page['page'] for page in pages] == [1, 3]
    assert any(chunk['page'] == 3 and 'default' in chunk['text'].lower()
               for chunk in make_chunks(pages, Config()))
    with pytest.raises(ValueError, match='Missing OCR data'):
        load_pdf(path, ocr_language='missing_language')

@pytest.fixture
def graph_and_calls():
    pytest.importorskip('langgraph')
    calls=[]
    def retrieve(q): return [{'text':'The default top-k is four.', 'page':2}]
    def grade(q,d): return Grade(relevant=q=='top-k?',reason='fixture')
    def answer(q,e): return GroundedAnswer(answer=next(iter(e.values()))['text'],evidence_ids=['0'])
    def search(q):
        calls.append(q)
        return [{'text':'Mock web evidence','url':'https://example.org'}]
    return build_graph(retrieve,grade,answer,search),calls

def test_t1(graph_and_calls):
    g,c=graph_and_calls
    r=g.invoke({'question':'top-k?'},{'configurable':{'thread_id':'1'}})
    assert r['origin']=='PDF' and r['sources']==['Page 2'] and not c and not r.get('__interrupt__')

@pytest.mark.parametrize('approval,origin',[(True,'web'),(False,'none')])
def test_t2_t3(graph_and_calls,approval,origin):
    from langgraph.types import Command
    g,c=graph_and_calls; cfg={'configurable':{'thread_id':'2'}}
    r=g.invoke({'question':'unrelated?'},cfg)
    assert r.get('__interrupt__') and not c
    r=g.invoke(Command(resume=approval),cfg)
    assert r['origin']==origin and len(c)==int(approval)
    if approval: assert r['sources']==['https://example.org']

def test_t4(graph_and_calls):
    g,c=graph_and_calls
    r=g.invoke({'question':'Who created LangGraph?'},{'configurable':{'thread_id':'4'}})
    assert r.get('__interrupt__') and not c

def test_blank_pdf(tmp_path):
    from pypdf import PdfWriter
    p=tmp_path/'blank.pdf'; w=PdfWriter(); w.add_blank_page(width=100,height=100); w.write(p)
    with pytest.raises(ValueError,match='no extractable text'): load_pdf(p)
