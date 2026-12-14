

| Project Title | AI-Powered Banking Support & Fraud Intelligence System using NLP \+ RAG |
| :---- | :---- |
| **Skills take away From This Project** | **Python scripting,Machine Learning, NLP, Retrieval Systems, Vector Databases & Similarity Search(FAISS),Streamlit** |
| **Domain** | **Banking & Finance** |

##  **Problem Statement**

Banks and financial institutions receive **large volumes of customer queries daily** related to: 

* Unauthorized transactions  
* Loan application status  
* KYC verification issues  
* Account access problems  
  Currently:  
* Responses are **manual, slow, and inconsistent**  
* Critical issues like **fraud detection are delayed**  
* Support teams rely on **fragmented knowledge sources** (policies, logs, past tickets)  
   **Core Problem:** There is no unified intelligent system that can **understand customer queries, retrieve relevant financial knowledge, and generate accurate, context-aware responses while identifying risk levels in real time.**

  ### **Business Value**

* Reduce response time (minutes → seconds)  
* Reduce support workload  
* Faster fraud detection  
* Improve customer satisfaction

  ### **Objective**

  Build an AI system that:  
* Automates customer support responses  
* Detects potential fraud cases  
* Assists human agents with decision-making

  ### **Sample Workflow:**

  **Input:**  
   Customer query:  
  > ***“I see a transaction of ₹10,000 I didn’t make”***  
  **System Actions:**  
1. Detect intent → Fraud / Unauthorized transaction  
2. Retrieve:  
   * Fraud policies  
   * Similar past cases  
   * Transaction patterns  
3. Generate:  
   * Suggested response  
   * Risk level (High ⚠️)  
   * Next action (Block card, escalate)

   # **Dataset:**

     **Link : [RAG\_Banking\_DataSet](https://drive.google.com/drive/folders/1VqSXY26XDWjqr3EQedSIcKIvzI5ypWKd?usp=sharing)**

   You can combine **multiple data sources**:

   ### **📁 1\. Customer Support Tickets Dataset**

* Fields:  
  * Query text  
  * Category (fraud, loan, KYC, etc.)  
  * Resolution

  ### **📁 2\. Banking Policy Documents (Unstructured)**

* KYC rules  
* Refund policies  
* Fraud handling procedures

   Format:

* PDFs / text files (for RAG ingestion)

  ### **📁 3\. Transaction Dataset (Structured)**

* Transaction ID  
* Amount  
* Location  
* Time  
* Fraud label 

   Use:

* For risk classification


  ### **📁 4\. Synthetic Data** 

  * Fraud scenarios  
  * Customer queries

# **Approach (System Design)**

## **🧠 Step 1: NLP Layer**

* Intent Classification:  
  * Fraud / Loan / KYC / General  
* Sentiment Analysis:  
  * Detect urgency or frustration

  ## **🔍 Step 2: RAG Pipeline**

* Convert documents → embeddings  
* Store in:  
  * FAISS / ChromaDB  
* Retrieve:  
  * Policies  
  * Past tickets  
  * Case histories

  ## **🤖 Step 3: Response Generation**

* LLM generates:  
  * Context-aware response  
  * Based on retrieved data

  ## **🚨 Step 4: Risk Classification(optional)**

* ML model or rules:  
  * High → Fraud  
  * Medium → Sensitive  
  * Low → General

  ## **⚡ Step 5: Action Layer (Important)**

* Suggest actions:  
  * Block card  
  * Escalate ticket  
  * Request documents

  ## **🖥 Step 6: Interface**

* Streamlit Dashboard:  
  * Query input  
  * Response output  
  * Risk indicator

  #  **Architecture:**

    User Query

      ↓

    Intent \+ Sentiment Model

      ↓

    Retriever (Vector DB)

      ↓

    RAG (LLM \+ Context)

      ↓

    Outputs:

    \- Response

    \- Risk Level (optional)

    \- Suggested Action


  # **Results / Expected Outcomes**

  ###  **Technical Outcomes**

* Accurate intent classification (\~85–95%)  
* Context-aware responses using RAG  
* Reduced hallucination via retrieval

  ### **Metrics to Show**

* Response accuracy  
* Retrieval relevance score

**Project Guidelines:**

1. **Coding Standards**  
   * Use meaningful names: Variables, functions, and database tables should have descriptive names.  
   * Follow PEP 8 (for Python): Maintain consistent formatting with proper indentation and spacing.  
   * Modularize your code: Break your code into functions or classes to enhance readability and reusability.  
   * Error handling: Implement try-except blocks for handling API errors and SQL exceptions.  
   * Document your code: Include docstrings and comments to explain logic and functions.  
2. **SQL Database Practices**  
   * Normalize tables: Avoid redundancy and ensure efficient data storage.  
   * Use indexes: Optimize query performance with appropriate indexing.  
   * Follow naming conventions: Use consistent and descriptive names for tables and fields.  
3.  **Streamlit Application Development**  
   * Interactive features: Ensure the UI is responsive, with interactive widgets for filters.  
   * Minimalist design: Keep the layout simple for a smooth user experience.  
   * Performance optimization: Avoid loading all data at once—use pagination or batch processing where possible.  
4. **General Best Practices**  
   * Test frequently: Regularly test each component (e.g., API requests, SQL queries, Streamlit app) during development.  
   * Backup your data: Maintain backups of your SQL database and code.  
   * Documentation: Provide a README file with setup instructions, project objectives, and a demo walkthrough.

**Reference:**

***\*\*If you don’t know how to approach the project, kindly refer to the project orientation recording provided in this table. (Available in English & Tamil)***

| Streamlit Doc | [https\://docs.streamlit.io/library/api-reference](https://docs.streamlit.io/library/api-reference) |
| :---- | :---- |
| **Project Live Evaluation Metrics** | [Project Live Evaluation](https://docs.google.com/document/u/0/d/1QisLD2kqDWFZJG2oDknKn2eMGi-Xq8oFPgA7UWSbcIQ/edit) |
| **Capstone Explanation Guideline** | [Capstone Explanation Guideline](https://docs.google.com/document/d/1gbhLvJYY7J73lu1g9c6C9LRJvYemiDOdRDAEMe632w8/edit) |
| **GitHub Reference** | [How to Use GitHub.pptx](https://docs.google.com/presentation/d/1XHCbgUOqbcXNUyQ87vTlKdKRgAbBxtkA/edit?usp=sharing&ouid=109735616107417446342&rtpof=true&sd=true) |
| **RAG\_Reference** | [RAG\_Notes.ipynb](https://colab.research.google.com/drive/1OUDILbUTKWvwLthZtaconW6mjqZnvyRe?usp=sharing) |
| **Project Orientation (English)** | [Project Orientation Session-AI-Powered Banking Support & Fraud Intelligence System using NLP + RAG(INT-AIML-C-WE-E-B1)](https://docs.google.com/document/d/1PvLklZ9s2llmsdR7izNLOmeZ9lWnKtDYIp19wR_YzRo/edit?usp=sharing) |

**Timeline:**

The project must be completed and submitted within **14 days from the assigned date.**

**PROJECT DOUBT CLARIFICATION SESSION ( PROJECT AND CLASS DOUBTS)**

**About Session:** The Project Doubt Clarification Session is a helpful resource for resolving questions and concerns about projects and class topics. It provides support in understanding project requirements, addressing code issues, and clarifying class concepts. The session aims to enhance comprehension and provide guidance to overcome challenges effectively.  
**Note: Book the slot at least before 12:00 Pm on the same day**

**Timing: Monday to Saturday (03:30 PM to 04:30 PM)**

**Session link:**  
[**https\://docs.google.com/document/d/1J7z\_Y2whgCtFDXixysXBNXqCuhXAYD9vkiNQ-7Q7XKs/edit?usp=sharing**](https://docs.google.com/document/d/1J7z_Y2whgCtFDXixysXBNXqCuhXAYD9vkiNQ-7Q7XKs/edit?usp=sharing)

**LIVE EVALUATION SESSION (CAPSTONE AND FINAL PROJECT)**

**About Session:** The Live Evaluation Session for Capstone and Final Projects allows participants to showcase their projects and receive real-time feedback for improvement. It assesses project quality and provides an opportunity for discussion and evaluation.  
**Note: This form will Open on Saturday and Sunday Only on Every Week**

**Timing: Monday-Saturday (5:30 PM to 6:30 PM)**

**Booking link : [https\://forms.gle/1m2Gsro41fLtZurRA](https://forms.gle/1m2Gsro41fLtZurRA)**  
      
