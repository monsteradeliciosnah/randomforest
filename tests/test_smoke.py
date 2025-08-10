def test_imports():
    import rainforest
    from rainforest.cli import app
    assert app is not None
