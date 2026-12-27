from streamlit.testing.v1 import AppTest

from src.config import ROOT


def markup(app):
    assert not app.exception
    return "".join(element.proto.body for element in app.get("html"))


def test_replay():
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=30).run()
    assert "Автомобиль #01" in markup(app)
    assert "data:image/svg+xml;base64," in markup(app)
    old = app.slider[0].value
    app.button[2].click().run()
    assert app.slider[0].value == old + 1
    app.selectbox[0].select("jam").run()
    app.selectbox[1].select(2).run()
    app.selectbox[2].select("CA").run()
    app.selectbox[3].select(5).run()
    app.slider[0].set_value(34).run()
    assert "Автомобиль #02" in markup(app) and ">CA<" in markup(app)
    assert app.slider[0].value == 34
    app.checkbox[2].uncheck().run()
    assert "Прогноз</span>" not in markup(app)
    app.button[0].click().run()
    assert app.button[0].label == "Пауза"
    app.button[0].click().run()
    assert "Старт" in app.button[0].label
