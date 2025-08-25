import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OllamaEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.schema import Document
from langchain.prompts import PromptTemplate
import traceback


st.set_page_config(
    page_title="Lofi Support Bot",
    page_icon="🤖",
    layout="centered"
)


st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #2E86AB;
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .user-message {
        background-color: #E3F2FD;
        border-left: 4px solid #2196F3;
        color: black;
    }
    .bot-message {
        background-color: #F1F8E9;
        border-left: 4px solid #4CAF50;
        color: black;
    }
    .stTextInput > div > div > input {
        border-radius: 20px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_chatbot():
    docs = [
        Document(page_content="How do I reset my password? To reset your password, go to settings and click 'Forgot Password'. You'll receive an email within 5 minutes."),
        Document(page_content="What is the refund policy? Refunds are available within 30 days of purchase. Premium customers get 60 days."),
        Document(page_content="How can I contact support? You can email support@example.com, call 123-456-7890, or use live chat 24/7."),
        Document(page_content="Our business hours are Monday-Friday 9AM-6PM EST. Emergency support available 24/7 for premium customers."),
        Document(page_content="To escalate an issue, say 'speak to human' and we'll connect you with our support team immediately."),
        Document(page_content="How do I update my profile? Go to Account Settings, click Edit Profile, make your changes and save."),
        Document(page_content="What payment methods do you accept? We accept all major credit cards, PayPal, and bank transfers."),
        Document(page_content="How do I cancel my subscription? Go to Billing in your account, select your plan, and click Cancel Subscription."),
    ]

    splitter = RecursiveCharacterTextSplitter(chunk_size=220, chunk_overlap=30)
    chunks = splitter.split_documents(docs)

    embedding = OllamaEmbeddings(model="nomic-embed-text:latest")  
    vectorstore = Chroma.from_documents(chunks, embedding)

    retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 3, "lambda_mult": 0.5})

    template = """You are Lofi, a friendly and helpful support assistant for Zain.

    Your job is to answer customer questions using the company FAQ documents provided in "Context".

    Instructions:
    - If the user's question matches information in the Context, answer using that information only.
    - If the question is about a problem or issue not covered in the Context, respond: 
    "I don’t have that in the company docs, but I can connect you to support."
    - If the user is just being friendly (e.g., saying hello, asking how you are), respond naturally and politely.
    - Keep answers short, clear, and professional.
    - Do not guess or invent information.
    - Do not use the Context to answer casual greetings.


    Context:
    {context}

    Question: {question}
    Lofi:"""



    prompt = PromptTemplate(input_variables=["context", "question"], template=template)

    llm = OllamaLLM(model="gemma:2b", temperature=0.5) 

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=False,
    )

    return qa_chain


def main():
    st.markdown('<h1 class="main-header">🤖 Lofi Support Bot</h1>', unsafe_allow_html=True)
    st.markdown("---")

    if 'qa_chain' not in st.session_state:
        with st.spinner("🔄 Initializing Lofi..."):
            try:
                st.session_state.qa_chain = initialize_chatbot()
                st.success("✅ Lofi is ready to help!")
            except Exception as e:
                st.error("❌ Failed to initialize chatbot.")
                st.text(traceback.format_exc())
                return

    if 'messages' not in st.session_state:
        st.session_state.messages = []
        welcome_msg = "Hi there! 👋 I'm Lofi, your friendly support assistant. I can help you with password resets, refunds, contact information, and more. What can I help you with today?"
        st.session_state.messages.append({"role": "assistant", "content": welcome_msg})

    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f'<div class="chat-message user-message"><strong>You:</strong> {message["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-message bot-message"><strong>Lofi:</strong> {message["content"]}</div>', unsafe_allow_html=True)

    user_input = st.chat_input("Type your message here...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.markdown(f'<div class="chat-message user-message"><strong>You:</strong> {user_input}</div>', unsafe_allow_html=True)

        with st.spinner("🤔 Thinking..."):
            try:
                response = st.session_state.qa_chain.run(user_input)
                if not response.strip():
                    response = "Hmm, I didn’t find anything in the docs. Want me to connect you to support?"

                st.session_state.messages.append({"role": "assistant", "content": response})
                st.markdown(f'<div class="chat-message bot-message"><strong>Lofi:</strong> {response}</div>', unsafe_allow_html=True)

            except Exception as e:
                error_msg = "I'm sorry, I'm having some technical difficulties right now. Please try again or contact our support team directly."
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                st.error(f"Error: {str(e)}")
                st.text(traceback.format_exc())

    
    with st.sidebar:
        st.markdown("### 🔧 Bot Info")
        st.info("""
        **Lofi Support Bot** can help with:
        - Password resets
        - Refund policies
        - Contact information
        - Business hours
        - Account management
        - Payment methods
        """)

        st.markdown("### 📊 Quick Stats")
        total_messages = len(st.session_state.messages)
        user_messages = len([m for m in st.session_state.messages if m["role"] == "user"])
        st.metric("Total Messages", total_messages)
        st.metric("Your Messages", user_messages)

        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        st.markdown("### 🚀 Need Human Help?")
        st.markdown("📧 support@example.com")
        st.markdown("📞 123-456-7890")

if __name__ == "__main__":
    main()