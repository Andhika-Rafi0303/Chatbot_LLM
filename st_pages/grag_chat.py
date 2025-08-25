import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from schema.streamhandler import StreamHandler
from schema.ollama_models_db import get_ollama_models
from schema.grag_settings import GraphRAG_System, process_uploaded_file, initialize_graphrag
import tempfile
import os
import json
import warnings

warnings.filterwarnings("ignore", category=Warning)

def init_graphrag_session_state():
    # Core GraphRAG system states
    if 'graphrag_system' not in st.session_state:
        st.session_state.graphrag_system = GraphRAG_System()

    # Chat and processing states
    if 'graphrag_messages' not in st.session_state:
        st.session_state.graphrag_messages = []
    if 'show_graphrag_chat' not in st.session_state:
        st.session_state.show_graphrag_chat = False
    if 'graphrag_process_ready' not in st.session_state:
        st.session_state.graphrag_process_ready = False
    if 'graphrag_processing_completed' not in st.session_state:
        st.session_state.graphrag_processing_completed = False
    if 'graph_built' not in st.session_state:
        st.session_state.graph_built = False

    # Experiment tracking states
    if 'graphrag_target_experiment' not in st.session_state:
        st.session_state.graphrag_target_experiment = None
    if 'graphrag_previous_experiment' not in st.session_state:
        st.session_state.graphrag_previous_experiment = "New Analysis"

    # Model and parameter tracking states
    if 'graphrag_previous_model' not in st.session_state:
        st.session_state.graphrag_previous_model = None
    if 'graphrag_previous_embedding' not in st.session_state:
        st.session_state.graphrag_previous_embedding = None
    if 'graphrag_previous_files' not in st.session_state:
        st.session_state.graphrag_previous_files = None
    if 'graphrag_previous_params' not in st.session_state:
        st.session_state.graphrag_previous_params = None

    # Graph-specific states
    if 'current_graph_data' not in st.session_state:
        st.session_state.current_graph_data = None
    if 'graph_analysis' not in st.session_state:
        st.session_state.graph_analysis = None
    if 'communities_detected' not in st.session_state:
        st.session_state.communities_detected = False

def setup_graphrag_model_selection():
    """Setup the embedding and LLM model selection interface for GraphRAG."""
    
    models = get_ollama_models()
    if not models:
        st.warning("🚨 Ollama is not running. Make sure to have Ollama API installed")
        return None, None, None, {}
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("🤖 **Select Models**")
        embedding_model = st.selectbox(
            "Select Embedding Model:",
            [
                "sentence-transformers/all-MiniLM-L6-v2",
                "sentence-transformers/all-mpnet-base-v2", 
                "sentence-transformers/paraphrase-MiniLM-L6-v2",
                "sentence-transformers/distilbert-base-nli-stsb-mean-tokens"
            ],
            format_func=lambda x: f"🔤 {x.split('/')[-1]}",
            key="graphrag_embedding_model_select"
        )
            
        llm_model = st.selectbox(
            "Select Language Model:",
            models,
            format_func=lambda x: f'🧠 {x}',
            key="graphrag_llm_model_select"
        )

    with col2:
        st.markdown("📤 **Upload Structured Data**")
        uploaded_files = st.file_uploader(
            "Upload CSV or Excel files:",
            type=['csv', 'xlsx', 'xls'],
            accept_multiple_files=True,
            help="Select CSV or Excel files for graph analysis",
            key="graphrag_file_uploader"
        )

        if uploaded_files:
            st.markdown(f"*✅ {len(uploaded_files)} files selected*")

    # GraphRAG Parameters
    st.markdown("⚙️ **Graph Analysis Parameters**")
    param_col1, param_col2, param_col3 = st.columns(3)
    
    with param_col1:
        community_algorithm = st.selectbox(
            "Community Detection:",
            ["louvain", "greedy"],
            help="Algorithm for detecting communities in the graph",
            key="graphrag_community_algorithm_select"
        )

    with param_col2:
        similarity_threshold = st.slider(
            "Numeric Similarity Threshold:",
            min_value=0.05,
            max_value=0.5,
            value=0.1,
            step=0.05,
            help="Threshold for numeric similarity relationships (lower = more connections)",
            key="graphrag_similarity_threshold_slider"
        )

    with param_col3:
        top_k_retrieval = st.slider(
            "Top K Retrieval:",
            min_value=5,
            max_value=20,
            value=10,
            step=1,
            help="Number of most relevant graph nodes to retrieve for each query",
            key="graphrag_top_k_retrieval_slider"
        )

    # Text Column Selection (if data is loaded)
    text_columns = []
    categorical_columns = []
    
    if st.session_state.current_graph_data is not None:
        df = st.session_state.current_graph_data
        
        st.markdown("📊 **Column Selection for Graph Building**")
        col_sel1, col_sel2 = st.columns(2)
        
        with col_sel1:
            text_columns = st.multiselect(
                "Select Text Columns:",
                df.select_dtypes(include=['object']).columns.tolist(),
                help="Columns containing text data for entity extraction",
                key="graphrag_text_columns_select"
            )
        
        with col_sel2:
            categorical_columns = st.multiselect(
                "Select Categorical Columns:",
                df.select_dtypes(include=['object']).columns.tolist(),
                help="Columns for categorical relationship building",
                key="graphrag_categorical_columns_select"
            )

    # Package parameters
    graph_params = {
        'community_algorithm': community_algorithm,
        'similarity_threshold': similarity_threshold,
        'top_k_retrieval': top_k_retrieval,
        'text_columns': text_columns,
        'categorical_columns': categorical_columns
    }

    # Check for changes
    current_params = {
        'model': llm_model,
        'embedding': embedding_model,
        'files': [f.name for f in uploaded_files] if uploaded_files else None,
        'graph_params': graph_params
    }

    if st.session_state.graphrag_previous_params != current_params:
        st.session_state.graphrag_process_ready = False
        st.session_state.show_graphrag_chat = False
        st.session_state.graphrag_processing_completed = False
        st.session_state.graph_built = False
    
    # Update previous states
    st.session_state.graphrag_previous_params = current_params

    return uploaded_files, embedding_model, llm_model, graph_params

def load_and_preview_data(uploaded_files):
    """Load and preview uploaded data files."""
    if not uploaded_files:
        return None
    
    try:
        # Load first file for preview
        uploaded_file = uploaded_files[0]
        file_type = uploaded_file.name.split('.')[-1].lower()
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_type}") as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_file_path = tmp_file.name
        
        # Load data based on file type
        if file_type == 'csv':
            df = pd.read_csv(tmp_file_path)
        elif file_type in ['xlsx', 'xls']:
            df = pd.read_excel(tmp_file_path)
        else:
            st.error(f"Unsupported file type: {file_type}")
            return None
        
        # Store in session state
        st.session_state.current_graph_data = df
        
        # Clean up temp file
        os.unlink(tmp_file_path)
        
        # Show preview
        st.markdown("📋 **Data Preview**")
        with st.expander("View Data Sample", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Rows", df.shape[0])
                st.metric("Columns", df.shape[1])
            with col2:
                st.write("**Column Types:**")
                for dtype in df.dtypes.value_counts().items():
                    st.write(f"• {dtype[0]}: {dtype[1]} columns")
            
            st.dataframe(df.head(10), use_container_width=True)
            
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def process_graphrag_documents(experiment_name, uploaded_files, embedding_model, llm_model, graph_params):
    """Process uploaded documents and build knowledge graph."""
    # Check requirements
    if not experiment_name:
        st.error("❌ Please enter an analysis name")
        return False
    
    if not uploaded_files:
        st.error("❌ Please upload data files first")
        return False
    
    if not graph_params.get('text_columns') and not graph_params.get('categorical_columns'):
        st.error("❌ Please select at least one text or categorical column")
        return False
    
    try:
        with st.spinner("🔄 Building Knowledge Graph..."):
            # Step 1: Load data
            progress_bar = st.progress(0)
            st.write("📥 Loading structured data...")
            
            # Process first file (can be extended for multiple files)
            uploaded_file = uploaded_files[0]
            file_type = uploaded_file.name.split('.')[-1].lower()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_type}") as tmp_file:
                tmp_file.write(uploaded_file.getbuffer())
                tmp_file_path = tmp_file.name
            
            df = st.session_state.graphrag_system.load_structured_data(tmp_file_path, file_type)
            progress_bar.progress(20)
            
            # Step 2: Setup embeddings
            st.write("🔤 Setting up embeddings...")
            st.session_state.graphrag_system.setup_embeddings(embedding_model)
            progress_bar.progress(40)
            
            # Step 3: Extract entities
            st.write("🏷️ Extracting entities...")
            entities = st.session_state.graphrag_system.extract_entities(
                graph_params['text_columns'],
                graph_params['categorical_columns']
            )
            progress_bar.progress(60)
            
            # Step 4: Build knowledge graph
            st.write("🕸️ Building knowledge graph...")
            relationship_rules = {
                f"similar_{col}": {
                    'type': 'numeric_similarity',
                    'column': col,
                    'threshold': graph_params['similarity_threshold'],
                    'weight': 0.5
                } for col in df.select_dtypes(include=['number']).columns
            }
            
            # Add categorical rules
            for col in graph_params['categorical_columns']:
                relationship_rules[f"same_{col}"] = {
                    'type': 'categorical_match',
                    'column': col,
                    'weight': 1.0
                }
            
            graph = st.session_state.graphrag_system.build_knowledge_graph(relationship_rules)
            progress_bar.progress(80)
            
            # Step 5: Detect communities
            st.write("🏘️ Detecting communities...")
            communities = st.session_state.graphrag_system.detect_communities(
                graph_params['community_algorithm']
            )
            st.session_state.communities_detected = True
            progress_bar.progress(90)
            
            # Step 6: Setup vector retrieval
            st.write("🔍 Setting up retrieval system...")
            st.session_state.graphrag_system.setup_vector_retrieval(graph_params['top_k_retrieval'])
            progress_bar.progress(100)
            
            # Clean up
            os.unlink(tmp_file_path)
            
            # Update session state
            st.session_state.show_graphrag_chat = True
            st.session_state.graphrag_messages = []
            st.session_state.graphrag_target_experiment = experiment_name  
            st.session_state.graphrag_process_ready = True
            st.session_state.graphrag_processing_completed = True
            st.session_state.graph_built = True
            
            # Store analysis results
            st.session_state.graph_analysis = st.session_state.graphrag_system.analyze_graph_structure()
            
            st.success(f"✅ Knowledge Graph built successfully!")
            st.balloons()
            
            return True
            
    except Exception as e:
        st.error(f"❌ Error processing data: {str(e)}")
        return False

def handle_graphrag_chat_interaction(llm_model):
    """Handle GraphRAG chat interface and interactions."""
    st.markdown("---")
    st.markdown("💬 **Graph Analysis Chat**")
    
    # Display graph insights first
    if st.session_state.graph_analysis:
        with st.expander("📊 Graph Analysis Summary", expanded=False):
            insights = st.session_state.graphrag_system.get_insights_summary()
            st.code(insights, language=None)
    
    # Display chat history
    for message in st.session_state.graphrag_messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and "graph" in message.get("content_type", ""):
                # Special handling for graph visualizations
                if message.get("graph_figure"):
                    st.plotly_chart(message["graph_figure"], use_container_width=True)
                else:
                    st.markdown(message["content"])
            else:
                st.markdown(message["content"])
    
    # Create chat input
    prompt = st.chat_input("Ask about your graph data analysis", key="graphrag_chat_input")

    # Handle new prompt
    if prompt:
        process_graphrag_chat_message(prompt, llm_model)

def process_graphrag_chat_message(prompt, llm_model):
    """Process a single GraphRAG chat message and generate response."""
    # Add user message to state and display it
    st.session_state.graphrag_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Check if user is asking for visualization
    viz_keywords = ["visualize", "graph", "plot", "show", "display", "chart"]
    is_viz_request = any(keyword in prompt.lower() for keyword in viz_keywords)
    
    # Create assistant message
    with st.chat_message("assistant"):
        if is_viz_request and st.session_state.graph_built:
            # Generate graph visualization
            try:
                st.write("🎨 Generating graph visualization...")
                fig = st.session_state.graphrag_system.visualize_graph()
                
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Add to message history with special content type
                    st.session_state.graphrag_messages.append({
                        "role": "assistant",
                        "content": "Here's the interactive graph visualization of your data:",
                        "content_type": "graph_visualization",
                        "graph_figure": fig
                    })
                else:
                    error_msg = "Unable to generate graph visualization."
                    st.error(error_msg)
                    st.session_state.graphrag_messages.append({
                        "role": "assistant", 
                        "content": error_msg
                    })
                    
            except Exception as e:
                error_msg = f"Error generating visualization: {str(e)}"
                st.error(error_msg)
                st.session_state.graphrag_messages.append({
                    "role": "assistant",
                    "content": error_msg
                })
        else:
            # Generate text response using retrieval chain
            response_placeholder = st.empty()
            stream_handler = StreamHandler(response_placeholder)
            
            try:
                retrieval_chain = st.session_state.graphrag_system.get_retrieval_chain(
                    llm_model,
                    stream_handler=stream_handler
                )
                
                response = retrieval_chain.invoke({
                    "query": prompt
                })
                
                final_response = response["result"].strip()
                
                # Add source information if available
                if "source_documents" in response and response["source_documents"]:
                    final_response += "\n\n**📚 Related Graph Nodes:**\n"
                    for i, doc in enumerate(response["source_documents"][:3]):
                        node_info = doc.metadata.get('node_id', f'Node {i+1}')
                        final_response += f"• {node_info}\n"
                
                # Update message history
                st.session_state.graphrag_messages.append({
                    "role": "assistant",
                    "content": final_response
                })
                
                # Ensure final response is displayed
                response_placeholder.markdown(final_response)
                
            except Exception as e:
                error_msg = f"Error generating response: {str(e)}"
                st.error(error_msg)
                st.session_state.graphrag_messages.append({
                    "role": "assistant",
                    "content": error_msg
                })

def render_graphrag_analysis_tab():
    """Render the GraphRAG Analysis tab content."""
    st.markdown("#### 🕸️ Graph Analysis Configuration")
    
    # Analysis selection
    analysis_names = ["New Analysis"]  # For now, just support new analysis
    
    selected_analysis = st.selectbox(
        "Select Graph Analysis",
        analysis_names,
        index=0,
        key="graphrag_analysis_selector"
    )
    
    # Clear messages if analysis selection changes
    if selected_analysis != st.session_state.graphrag_previous_experiment:
        st.session_state.graphrag_messages = []
        st.session_state.show_graphrag_chat = False
        st.session_state.graphrag_process_ready = False
        st.session_state.graphrag_previous_experiment = selected_analysis
        st.session_state.graph_built = False
    
    is_new_analysis = selected_analysis == "New Analysis"
    
    if is_new_analysis:
        # Show model selection and configuration for new analysis
        uploaded_files, embedding_model, llm_model, graph_params = setup_graphrag_model_selection()
        if not llm_model:  # Ollama not running
            return

        # Load and preview data if files are uploaded
        if uploaded_files:
            df = load_and_preview_data(uploaded_files)
            # Note: Column selection UI is already handled within setup_graphrag_model_selection()
            # when st.session_state.current_graph_data is available

        analysis_name = st.text_input(
            "📝 Name your Graph Analysis",
            key="graphrag_analysis_name_input",
            placeholder="e.g., Customer Behavior Analysis"
        )
    else:
        analysis_name = selected_analysis
        # For future: load existing analysis
        models = get_ollama_models()
        if not models:
            st.warning("Ollama is not running. Make sure to have Ollama API installed.")
            return
        llm_model = models[0] if models else None
    
    # Process control
    process_ready = st.checkbox(
        "🚀 Start Graph Analysis", 
        key="graphrag_process_ready_checkbox", 
        value=st.session_state.graphrag_process_ready
    )
    
    if process_ready:
        if is_new_analysis:
            # Process new analysis
            success = process_graphrag_documents(
                analysis_name, uploaded_files, embedding_model, llm_model, graph_params
            )
            if success:
                st.session_state.show_graphrag_chat = True
                # Show chat interface immediately after processing
                handle_graphrag_chat_interaction(llm_model)
        # For future: handle loading existing analysis
    else:
        # Reset states when unchecking the process button
        st.session_state.show_graphrag_chat = False
        st.session_state.graphrag_messages = []
        st.session_state.graph_built = False

def run():
    """Main GraphRAG application function."""
    
    init_graphrag_session_state()   # Initialize streamlit session state
    
    # Render the application header
    st.markdown('''
    <div class="header-container">
        <h1 style="color: #2E86AB; margin: 0;">🕸️ GraphRAG Analytics</h1>
        <p class="header-subtitle">🔗 Knowledge Graph-based Analysis for Structured Data</p>
    </div>
    ''', unsafe_allow_html=True)
    
    # Add some custom CSS for better styling
    st.markdown("""
    <style>
    .header-container {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #f0f8ff, #e6f3ff);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .header-subtitle {
        color: #666;
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    render_graphrag_analysis_tab()

if __name__ == "__main__":
    run()