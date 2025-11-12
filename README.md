# a3-bank-account-fraud-demo

## Setup Dependencies

I assume you have Python >=3.9.6 and pip installed.

```bash
git clone https://github.com/your-username/a3-bank-account-fraud-demo.git
```
```bash
cd a3-bank-account-fraud-demo
```

```bash
pip3 install -r requirements.txt
```

### download data source from kaggle

```bash
curl -L -o bank-account-fraud-dataset-neurips-2022.zip https://www.kaggle.com/api/v1/datasets/download/sgpjesus/bank-account-fraud-dataset-neurips-2022
```

```bash
unzip bank-account-fraud-dataset-neurips-2022.zip
```

## Run Demo

```bash
python3 compare_all_variants.py
```

## Generate Chart

```bash
python3 visualizations.py
```
