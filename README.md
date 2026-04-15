# Totem de Reconhecimento Facial (Python + PostgreSQL)

Projeto inicial para controle de passagem com:
- cadastro facial de funcionários;
- armazenamento de dados no PostgreSQL;
- totem com webcam que reconhece o rosto e registra horário;
- slideshow automático quando ninguém passa por 3 segundos.

## Estrutura

- `data/faces/<employee_code>/` → fotos capturadas no cadastro
- `models/` → modelos ONNX de detecção e reconhecimento facial
- `assets/slides/` → imagens de slide em idle do totem
- `src/face_totem/` → código principal

## Requisitos

- Python (já instalado)
- PostgreSQL ativo
- Webcam
- GPU compatível (opcional, mas recomendado)

## Passo a passo

1. Entre na pasta do projeto:

```powershell
cd $HOME\Desktop\totem_reconhecimento_facial
```

2. Ative o ambiente virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Crie o banco no PostgreSQL (uma vez):

```sql
CREATE DATABASE face_totem;
```

4. Configure variáveis:

```powershell
Copy-Item .env.example .env
```

Edite o `DATABASE_URL` no arquivo `.env` com usuário/senha corretos do seu PostgreSQL.

5. Baixe os modelos de IA:

```powershell
python .\download_models.py
```

6. Crie as tabelas:

```powershell
python .\init_db.py
```

7. Cadastre um funcionário:

```powershell
python .\enroll_user.py --employee-code 12345 --name "Maria Silva" --department "RH" --samples 8
```

8. Rode o totem:

```powershell
python .\run_totem.py
```

## Comportamento do totem

- Reconhece rosto pela webcam.
- Quando reconhece acima do limiar (`MATCH_THRESHOLD`), grava evento em `passage_events`.
- Evita gravações repetidas imediatas pelo `EVENT_COOLDOWN_SECONDS`.
- Se ficar sem rosto por `IDLE_SECONDS` (3 segundos por padrão), entra no slideshow com imagens da pasta `assets/slides`.
- Tecla `Q` fecha o modo totem/cadastro.

## Ajustes recomendados para alta precisão

- Capturar de 8 a 12 amostras por funcionário.
- Usar iluminação frontal e estável no totem.
- Posicionar webcam na altura dos olhos.
- Ajustar `MATCH_THRESHOLD` entre 0.35 e 0.45 conforme testes reais.
- Reforçar cadastro periódico para mudanças de aparência.

## Escalabilidade (4000 funcionários)

Para 4000 funcionários este projeto funciona como MVP. Em produção, recomenda-se:
- cache em memória com atualização incremental;
- índices e particionamento por período em `passage_events`;
- serviço dedicado para inferência e fila para gravação de eventos;
- monitoramento de latência, taxa de falso positivo/negativo e disponibilidade.
