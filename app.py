import streamlit as st
from dotenv import load_dotenv
import os
import tempfile
from typing import TypedDict, List
import langchain
import asyncio

# Create and set a new event loop for the current thread to solve gRPC/asyncio conflict
asyncio.set_event_loop(asyncio.new_event_loop())

# Manually set all legacy global flags to prevent initialization errors
langchain.verbose = False
langchain.debug = False
langchain.llm_cache = None

# LangChain and LangGraph imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END, START

# --- 1. State Definition for the Graph ---
class InterviewState(TypedDict):
    """Represents the state of our interview graph."""
    resume_analysis: str
    interview_questions: str
    chat_history: List[BaseMessage]
    current_question: str
    current_phase: str

# --- 2. Helper LLM Functions (Analysis, Question Generation) ---

def get_document_text(uploaded_file):
    """Extracts text from the uploaded document (PDF or DOCX)."""
    text = ""
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
    try:
        loader_cls = PyPDFLoader if uploaded_file.type == "application/pdf" else Docx2txtLoader
        loader = loader_cls(tmp_file_path)
        documents = loader.load()
        text = "\n".join(doc.page_content for doc in documents)
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None
    finally:
        os.remove(tmp_file_path)
    return text

def analyze_resume_with_gemini(resume_text: str) -> str:
    """Uses Gemini to provide an initial analysis of the resume."""
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.2)
    prompt = ChatPromptTemplate.from_template(
        "You are an expert HR analyst. Analyze this resume: {resume_text} and extract: 1. Key Skills, 2. Experience Summary, 3. Potential Roles."
    )
    chain = prompt | llm
    return chain.invoke({'resume_text': resume_text}).content

def infer_seniority_level(analysis_text: str) -> str:
    """Analyzes the resume summary to infer the candidate's seniority level."""
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.0)
    prompt = ChatPromptTemplate.from_template(
        "Based on the following resume analysis, classify the candidate's professional seniority level. Respond with only 'Junior', 'Mid-level', or 'Senior'.\n\nAnalysis:\n{analysis}"
    )
    chain = prompt | llm
    result = chain.invoke({'analysis': analysis_text}).content
    
    if "senior" in result.lower(): return "Senior"
    if "mid-level" in result.lower() or "mid" in result.lower(): return "Mid-level"
    return "Junior"

def generate_deep_interview_questions(analysis_text: str, seniority_level: str) -> str:
    """Uses Gemini to generate deep, situational interview questions tailored to seniority."""
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.8)
    prompt_template = """
    You are a Staff Engineer and hiring manager. Based on the resume analysis and candidate's seniority ({seniority}), generate a list of interview questions.
    - Generate 2 thoughtful Behavioral questions.
    - Generate 3 DEEP Technical questions targeting key skills.
    - DO NOT ask simple 'what is' questions. Instead, create problem-solving, scenario-based, or design-choice questions.
    - For Senior candidates, ask about system design and architecture. For Junior, focus on applied core concepts.
    - Format with "Behavioral Questions" and "Deep Technical Questions" headers.

    Resume Analysis:\n{analysis}
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = prompt | llm
    return chain.invoke({'analysis': analysis_text, 'seniority': seniority_level}).content

def generate_follow_up_question(last_question: str, last_answer: str) -> str:
    """Generates a single, insightful follow-up question."""
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.8)
    prompt = ChatPromptTemplate.from_template(
        """You are a sharp interviewer. The candidate just answered a question. Generate ONE insightful follow-up question that probes deeper into their response.
        
        Original Question: {question}
        Candidate's Answer: {answer}

        Your Insightful Follow-up Question:
        """
    )
    chain = prompt | llm
    return chain.invoke({"question": last_question, "answer": last_answer}).content

# --- 3. LangGraph Agent Nodes and Graph Definition ---

def get_next_question_and_phase(state: InterviewState):
    all_questions_text = state['interview_questions']
    ai_messages_content = [msg.content for msg in state['chat_history'] if isinstance(msg, AIMessage)]
    is_technical_section = False
    for line in all_questions_text.splitlines():
        if "technical questions" in line.lower():
            is_technical_section = True
        if line.strip() and "?" in line and not any(line.strip() in msg for msg in ai_messages_content):
            phase = "Tech" if is_technical_section else "HR"
            return {"current_question": line.strip(), "current_phase": phase}
    return {"current_question": "END", "current_phase": "End"}

def hr_agent_node(state: InterviewState):
    question = state['current_question']
    full_question = "From an HR perspective: " + question
    return {"chat_history": state['chat_history'] + [AIMessage(content=full_question)]}

def tech_agent_node(state: InterviewState):
    question = state['current_question']
    full_question = "Diving into the technical details: " + question
    return {"chat_history": state['chat_history'] + [AIMessage(content=full_question)]}

def feedback_agent_node(state: InterviewState):
    history = state['chat_history']
    formatted_history = "\n".join(f"{'Interviewer' if isinstance(msg, AIMessage) else 'Candidate'}: {msg.content}" for msg in history)
    feedback_llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.5)
    feedback_prompt = ChatPromptTemplate.from_template(
        """You are an expert interview coach. Analyze the following mock interview transcript and provide constructive feedback to the 'Candidate'.
        Focus on clarity, use of the STAR method for behavioral questions, and technical depth. Provide one or two key suggestions for improvement.
        Keep the feedback positive and encouraging.
        
        Transcript:\n{transcript}\n\nYour Feedback:"""
    )
    feedback_chain = feedback_prompt | feedback_llm
    feedback_result = feedback_chain.invoke({"transcript": formatted_history}).content
    feedback_message = "--- INTERVIEW COMPLETE ---\n\n**Here is your performance feedback:**\n\n" + feedback_result
    return {"chat_history": history + [AIMessage(content=feedback_message)]}

def route_to_agent(state: InterviewState):
    phase = state['current_phase']
    if phase == "HR": return "hr_agent"
    if phase == "Tech": return "tech_agent"
    else: return "feedback_agent"

# Define the graph
workflow = StateGraph(InterviewState)
workflow.add_node("question_manager", get_next_question_and_phase)
workflow.add_node("hr_agent", hr_agent_node)
workflow.add_node("tech_agent", tech_agent_node)
workflow.add_node("feedback_agent", feedback_agent_node)

# --- KEYERROR FIX: Explicitly connect the START to our first node ---
workflow.add_edge(START, "question_manager")

workflow.add_conditional_edges(
    "question_manager",
    route_to_agent,
    {"hr_agent": "hr_agent", "tech_agent": "tech_agent", "feedback_agent": "feedback_agent"}
)
workflow.add_edge("hr_agent", "question_manager")
workflow.add_edge("tech_agent", "question_manager")
workflow.add_edge("feedback_agent", END)

app = workflow.compile()

# --- 4. Streamlit Application UI ---
def main():
    st.set_page_config(page_title="AI Interview Coach", page_icon="🤖")
    st.title("🤖 AI-Powered Resume & Interview Coach")

    if "chat_history" not in st.session_state: st.session_state.chat_history = []
    if "analysis" not in st.session_state: st.session_state.analysis = None
    if "questions" not in st.session_state: st.session_state.questions = None
    if "last_interaction" not in st.session_state: st.session_state.last_interaction = None

    with st.sidebar:
        st.header("1. Your Resume")
        uploaded_file = st.file_uploader("Upload resume (PDF/DOCX)", type=["pdf", "docx"])
        if st.button("Analyze Resume & Generate Questions"):
            if uploaded_file:
                with st.spinner("Performing deep analysis..."):
                    resume_text = get_document_text(uploaded_file)
                    if resume_text:
                        st.session_state.analysis = analyze_resume_with_gemini(resume_text)
                        seniority = infer_seniority_level(st.session_state.analysis)
                        st.info(f"Inferred Candidate Level: **{seniority}**")
                        st.session_state.questions = generate_deep_interview_questions(st.session_state.analysis, seniority)
                        st.session_state.chat_history = [AIMessage(content="Hello! I'm your AI interview panel. We've analyzed your resume. Let's begin.")]
                        st.session_state.last_interaction = None
                        st.success("Analysis Complete! The interview is ready.")
                    else:
                        st.error("Failed to extract text from resume.")
            else:
                st.warning("Please upload a resume first.")

    st.header("2. Your Mock Interview")
    
    if not st.session_state.questions:
        st.info("Upload and analyze your resume to begin.")
        return

    for msg in st.session_state.chat_history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        st.chat_message(role).write(msg.content)

    if st.session_state.last_interaction:
        if st.button("Go Deeper On This Topic"):
            with st.spinner("Generating follow-up question..."):
                follow_up_question = generate_follow_up_question(
                    last_question=st.session_state.last_interaction['question'],
                    last_answer=st.session_state.last_interaction['answer']
                )
                st.session_state.chat_history.append(AIMessage(content=follow_up_question))
                st.session_state.last_interaction = None
                st.rerun()

    if user_input := st.chat_input("Your answer..."):
        last_ai_question = st.session_state.chat_history[-1].content
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        st.session_state.last_interaction = {"question": last_ai_question, "answer": user_input}
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    inputs = {
                        "resume_analysis": st.session_state.analysis,
                        "interview_questions": st.session_state.questions,
                        "chat_history": st.session_state.chat_history,
                        "current_question": "",
                        "current_phase": "",
                    }
                    
                    final_state = app.invoke(inputs)
                    st.session_state.chat_history = final_state['chat_history']
                except KeyError as e:
                    st.error(f"Graph state error: {e}. Please try again or restart the interview.")
                    if st.button("Reset Interview"):
                        st.session_state.chat_history = []
                        st.session_state.last_interaction = None
                        st.rerun()
                except Exception as e:
                    st.error(f"An error occurred: {e}")
        st.rerun()

if __name__ == "__main__":
    load_dotenv()
    main()