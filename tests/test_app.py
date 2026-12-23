from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]


def button(app,label): return next(b for b in app.button if b.label==label)


def test_clustering_explorer_assignment_and_persistence():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=90).run()
    app.radio(key='route').set_value('Experiments').run()
    button(app,'Run clustering').click().run()
    assert not app.exception and not app.error
    app.radio(key='route').set_value('Cluster explorer').run()
    assert not app.exception
    button(app,'Save topic name').click().run()
    button(app,'Assign to fitted clusters').click().run()
    assert len(app.session_state['assignment'])==2
    # The export tab is computed in the same run and must retain source metadata.
    exported_tables=[d.value for d in app.dataframe if 'studio_cluster' in d.value.columns]
    assert exported_tables and 'ticket_id' in exported_tables[0]
    assert 'channel' in exported_tables[0]
    app.radio(key='route').set_value('Overview').run()
    app.radio(key='route').set_value('Cluster explorer').run()
    assert app.session_state['run'] is not None
    app.radio(key='route').set_value('Data workspace').run()
    assert not app.exception
    app.radio(key='route').set_value('Guide').run()
    assert not app.exception
