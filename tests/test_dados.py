from src import config


def test_leitura_correta_da_base(df_completo):
    assert df_completo.shape == (41188, 21)


def test_variavel_alvo_existe_e_so_tem_yes_no(df_completo):
    assert config.COLUNA_ALVO in df_completo.columns
    assert set(df_completo[config.COLUNA_ALVO].unique()) == {"yes", "no"}


def test_distribuicao_das_classes(df_completo):
    cont = df_completo[config.COLUNA_ALVO].value_counts()
    assert cont["no"] == 36548 and cont["yes"] == 4640


def test_base_bruta_nao_tem_nulos_do_pandas(df_completo):
    assert df_completo.isnull().sum().sum() == 0
