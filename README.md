Cloud-Based Parallel Data Processing Service
A course project for SICT 4313 – Cloud and Distributed Systems.
This project implements a data processing service using Python, Apache Spark, and Gradio. It provides a graphical interface for uploading datasets, performing data quality checks, cleaning data, generating statistical analytics, running machine learning algorithms, and evaluating processing performance.
The project also includes cloud-based Spark experiments conducted using Databricks Serverless.
Features
Upload and process CSV, JSON, and Parquet datasets.
Display dataset schema and data preview.
Detect missing values, duplicate records, and abnormal values.
Perform data cleaning and missing-value handling.
Generate statistical analytics and visualizations.
Apply machine learning algorithms using Spark MLlib: 
oK-Means Clustering.
oLinear Regression.
oFP-Growth Association Analysis.
oIsotonic Regression.
Compare Spark performance under different partition configurations.
Save processing results as JSON.
Maintain job history and execution information.
Download analysis results through the Gradio interface.
Perform cloud-based processing experiments using Databricks Serverless.
Save cleaned datasets in Parquet format in a Databricks Volume.
Project Structure
Cloud-Based-Parallel-Data-Processing-Service/
│
├── app_gradio.py
├── process.py
├── main.ipynb
├── requirements.txt
├── README.md
├── run.ps1
├── .gitignore
│
└── data/
    ├── sample_data.csv
    ├── sample_data.json
    └── sample_data.parquet
Technologies Used
Python 3.13.17
Apache Spark / PySpark 4.0.1
Gradio 6.33.0
Pandas
Plotly
NumPy
SciPy
PyArrow
Java JDK 17
Databricks Serverless
Git and GitHub
Local Installation and Execution
Requirements
Windows operating system.
Python 3.13 or compatible version.
Java Development Kit (JDK 17).
Installation
1.Clone the repository:
git clone [https://github.com/mufid-2004/Cloud-Based-Parallel-Data-Processing-Service]
2.Navigate to the project directory:
cd Cloud-Based-Parallel-Data-Processing-Service
3.Create a virtual environment:
python -m venv .venv
4.Activate the environment:
.\.venv\Scripts\Activate.ps1
5.Install dependencies:
pip install -r requirements.txt
6.Configure Java JDK 17 if it is not already configured:
$env:JAVA_HOME = "C:\Path\To\JDK-17"
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
Run the Application
Execute:
.\run.ps1
Alternatively:
python app_gradio.py
The Gradio application runs locally and may also generate a temporary public sharing link when sharing is enabled.
How to Use the Application
1.Start the Gradio application.
2.Open the application through the displayed browser URL.
3.Upload a CSV, JSON, or Parquet dataset, or select an available sample dataset.
4.Select the target column when required.
5.Choose the desired analysis and performance options.
6.Start the processing operation.
7.Review the results in the application tabs: 
oStatistics & Analytics
oMachine Learning
oPerformance
oJobs
8.Download the generated JSON results if needed.
Cloud Experiments Using Databricks
Cloud-based experiments were conducted using Databricks Serverless.
The cloud environment was used to:
Read CSV, JSON, and Parquet datasets.
Perform data quality checks and data cleaning.
Generate statistical analytics.
Run K-Means, Linear Regression, and FP-Growth using Spark MLlib.
Evaluate performance under different partition configurations.
Save the cleaned dataset in Parquet format in a managed Databricks Volume.
The cleaned dataset contained 17 records and 6 columns after data cleaning and duplicate removal.
Important: The Gradio application runs locally. Databricks was used separately for cloud-based Spark experiments; the Gradio application was not deployed as a permanent Databricks web application.
Performance Evaluation
The performance experiments compared Spark execution using different partition configurations:
1 partition
2 partitions
4 partitions
8 partitions
Execution time, speedup, and efficiency were calculated and analyzed.
The cloud experiment used Databricks Serverless, where the underlying compute resources are managed by the platform.
Important: Changing the number of partitions is not equivalent to changing the number of physical machines or worker nodes. The experiment evaluates partition-level parallel processing, not a manually configured multi-node cluster.
Repository
GitHub Repository: [https://github.com/mufid-2004/Cloud-Based-Parallel-Data-Processing-Service]
Project Team
Mufid Nemer Awad Shehadeh 120220424
Mahmoud Shaaban Khamis Shurrab 120221207
Raed Rabee Helmi Al-Hallaq 120220871
Course
SICT 4313 – Cloud and Distributed Systems

