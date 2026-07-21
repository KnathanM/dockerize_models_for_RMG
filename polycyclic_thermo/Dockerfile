FROM condaforge/miniforge3:latest

WORKDIR /app

RUN conda create -n server_env conda-forge::python=3.11 && \
    conda install -n server_env conda-forge::chemprop conda-forge::fastapi conda-forge::uvicorn conda-forge::pydantic conda-forge::requests && \
    conda clean -a -y

COPY server.py .
COPY custom_featurizer.py .
COPY converted_models .

EXPOSE 8000

CMD ["conda", "run", "--no-capture-output", "-n", "server_env", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]