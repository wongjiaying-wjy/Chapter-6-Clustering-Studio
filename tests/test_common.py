import io
from pathlib import Path
import socket
import pandas as pd
import pytest
from clustering_studio.text import clean_text, CleaningConfig, prepare_frame
from clustering_studio.io_utils import read_table, csv_bytes, excel_bytes, pdf_pages, validate_public_url


def test_unicode_cleaning_missing_values_and_duplicates():
    assert 'café' in clean_text('Café research',CleaningConfig(stopwords='None'))
    assert clean_text('saya dan data',CleaningConfig(stopwords='Malay'))=='data'
    raw=pd.DataFrame({'text':[None,'Useful data','Useful data','   ','other science'],'label':['A','A','A','B','B']})
    frame,audit=prepare_frame(raw,'text','label')
    assert len(frame)==2
    assert audit['missing_rows']==1 and audit['empty_rows']==1 and audit['duplicate_rows']==1
    assert not frame.text.str.contains('None').any()
    bad=pd.DataFrame({'text':['same text','same text'],'label':['A','B']})
    with pytest.raises(ValueError,match='conflicting labels'): prepare_frame(bad,'text','label')


def test_csv_excel_roundtrip_and_spreadsheet_formula_escaping():
    data=pd.DataFrame({'text':['hello','café','=2+3'],'label':['A','B','C']})
    csv=read_table(csv_bytes(data),'data.csv')
    excel=read_table(excel_bytes(data),'data.xlsx')
    assert csv.text.iloc[1]=='café' and excel.text.iloc[1]=='café'
    assert csv.text.iloc[2].startswith("'=") and excel.text.iloc[2].startswith("'=")


def test_public_csv_url_blocks_local_network(monkeypatch):
    with pytest.raises(ValueError,match='public HTTPS'): validate_public_url('http://localhost/data.csv')
    monkeypatch.setattr(socket,'getaddrinfo',lambda *args,**kwargs:[(socket.AF_INET,socket.SOCK_STREAM,6,'',('127.0.0.1',443))])
    with pytest.raises(ValueError,match='private network'): validate_public_url('https://example.test/data.csv')


def test_sample_pdf_preserves_page_numbers():
    path=Path(__file__).resolve().parents[1]/'samples/sample_documents.pdf'
    pages=pdf_pages(path.read_bytes(),path.name)
    assert len(pages)==2
    assert [p['page'] for p in pages]==[1,2]
    assert all(p['text'].strip() for p in pages)
