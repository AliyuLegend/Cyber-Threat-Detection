# app.py - FIXED VERSION
# Streamlit interface with improved manual input detection

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import time
from datetime import datetime
from data_loader import DataLoader
from model import ThreatDetectionModel

# Page configuration
st.set_page_config(
    page_title="Cyber Threat Detection System", 
    layout="wide", 
    page_icon="🛡️"
)

# Title and description
st.title("🛡️ Real-Time Cyber Threat Detection System")
st.markdown("**Machine Learning-Based Network Intrusion Detection using Random Forest**")

# Sidebar
st.sidebar.header("System Controls")

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'data_loader' not in st.session_state:
    st.session_state.data_loader = None
if 'preprocessing_objects' not in st.session_state:
    st.session_state.preprocessing_objects = None
if 'test_data' not in st.session_state:
    st.session_state.test_data = None

# Main application tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dataset & Training", 
    "🔍 Real-Time Detection", 
    "📈 Model Performance", 
    "ℹ️ About"
])

# ============================================================================
# TAB 1: Dataset & Training
# ============================================================================

with tab1:
    st.header("Dataset Loading and Model Training")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("Load Dataset and Train Model", type="primary"):
            # Initialize data loader
            data_loader = DataLoader()
            
            # Load dataset
            with st.spinner("Loading dataset..."):
                data = data_loader.load_dataset()
            
            if data is not None:
                st.success(f"Dataset loaded successfully! Shape: {data.shape}")
                
                # Display dataset info
                st.subheader("Dataset Preview")
                st.dataframe(data.head(10))
                
                # Show class distribution
                st.subheader("Class Distribution")
                fig, ax = plt.subplots(figsize=(8, 4))
                data['label'].value_counts().plot(
                    kind='bar', 
                    ax=ax, 
                    color=['green', 'red']
                )
                ax.set_title("Distribution of Normal vs Attack Traffic")
                ax.set_xlabel("Class")
                ax.set_ylabel("Count")
                st.pyplot(fig)
                
                # Preprocess data
                with st.spinner("Preprocessing data..."):
                    X, y = data_loader.preprocess_data(data)
                    X_train, X_test, y_train, y_test = data_loader.split_data(X, y)
                
                st.success(
                    f"Data preprocessed! Training: {len(X_train)}, Test: {len(X_test)}"
                )
                
                # Train model
                threat_model = ThreatDetectionModel()
                threat_model.train(X_train, y_train)
                
                # Store in session state
                st.session_state.model = threat_model
                st.session_state.data_loader = data_loader
                st.session_state.preprocessing_objects = data_loader.get_preprocessing_objects()
                st.session_state.test_data = {'X_test': X_test, 'y_test': y_test}
                st.session_state.model_trained = True
                
                # Evaluate model
                results = threat_model.evaluate(X_test, y_test)
                
                st.success(
                    f"✅ Model trained successfully! Test Accuracy: {results['accuracy']:.2%}"
                )
    
    with col2:
        st.info(
            "**Instructions:**\n\n"
            "1. Click the button to download the NSL-KDD dataset\n"
            "2. The system will automatically preprocess the data\n"
            "3. Random Forest model will be trained\n"
            "4. You can then use the model for real-time detection"
        )

# ============================================================================
# TAB 2: Real-Time Detection
# ============================================================================

with tab2:
    st.header("Real-Time Threat Detection")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Please train the model first in the 'Dataset & Training' tab!")
    else:
        st.success("✅ Model is ready for detection!")
        
        # Create two detection modes
        detection_mode = st.radio(
            "Choose Detection Mode:",
            ["Manual Input", "Random Simulation", "Continuous Monitoring"],
            horizontal=True
        )
        
        st.markdown("---")
        
        # ====================================================================
        # MODE 1: MANUAL INPUT (FIXED VERSION)
        # ====================================================================
        
        if detection_mode == "Manual Input":
            st.subheader("📝 Manual Network Traffic Input")
            st.markdown("Enter network connection parameters to detect potential threats:")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### Basic Connection Info")
                
                duration = st.number_input(
                    "Connection Duration (seconds)",
                    min_value=0,
                    max_value=10000,
                    value=0,
                    help="How long the connection lasted. Normal: 0-100s, Suspicious: Very short or very long"
                )
                
                protocol_type = st.selectbox(
                    "Protocol Type",
                    options=["tcp", "udp", "icmp"],
                    help="Network protocol used. TCP is most common for normal traffic"
                )
                
                service = st.selectbox(
                    "Service",
                    options=["http", "ftp", "smtp", "ssh", "telnet", "domain", "pop_3", 
                            "ftp_data", "private", "other", "eco_i"],
                    help="The network service on the destination"
                )
                
                flag = st.selectbox(
                    "Connection Flag",
                    options=["SF", "S0", "REJ", "RSTR", "RSTO", "SH", "S1", "S2", "RSTOS0", "S3", "OTH"],
                    help="SF=Normal, S0/REJ=Failed connection (suspicious)"
                )
                
            with col2:
                st.markdown("### Data Transfer")
                
                src_bytes = st.number_input(
                    "Source Bytes (bytes sent FROM source)",
                    min_value=0,
                    max_value=1000000000,
                    value=0,
                    help="Amount of data sent. Normal: 100-5000, Suspicious: 0 or extremely high"
                )
                
                dst_bytes = st.number_input(
                    "Destination Bytes (bytes sent TO destination)",
                    min_value=0,
                    max_value=1000000000,
                    value=0,
                    help="Amount of data received. Normal: 100-5000"
                )
                
                st.markdown("### Security Indicators")
                
                num_failed_logins = st.number_input(
                    "Number of Failed Login Attempts",
                    min_value=0,
                    max_value=10,
                    value=0,
                    help="Failed login attempts. Normal: 0, Attack: 1+"
                )
                
                logged_in = st.selectbox(
                    "Successfully Logged In?",
                    options=[1, 0],
                    format_func=lambda x: "Yes" if x == 1 else "No",
                    help="Whether login was successful"
                )
                
                count = st.number_input(
                    "Connection Count (connections to same host)",
                    min_value=0,
                    max_value=1000,
                    value=1,
                    help="Number of connections to same host. Normal: 1-100, Port Scan: 500+"
                )
            
            st.markdown("---")
            
            # Detection button
            if st.button("🔍 Detect Threat", type="primary", use_container_width=True):
                model = st.session_state.model
                prep_obj = st.session_state.preprocessing_objects
                
                # IMPROVED: Calculate intelligent derived features based on user input
                
                # Determine if connection is suspicious based on flag
                is_error_connection = 1 if flag in ['S0', 'REJ', 'RSTR', 'RSTO', 'RSTOS0'] else 0
                
                # Calculate error rates based on flag and count
                if flag in ['S0', 'REJ']:
                    serror_rate = 1.0 if count > 10 else 0.5
                    srv_serror_rate = 1.0 if count > 10 else 0.5
                    rerror_rate = 0.0
                    srv_rerror_rate = 0.0
                elif flag in ['RSTR', 'RSTO', 'RSTOS0']:
                    serror_rate = 0.0
                    srv_serror_rate = 0.0
                    rerror_rate = 1.0 if count > 10 else 0.5
                    srv_rerror_rate = 1.0 if count > 10 else 0.5
                else:
                    serror_rate = 0.0
                    srv_serror_rate = 0.0
                    rerror_rate = 0.0
                    srv_rerror_rate = 0.0
                
                # Calculate service and host rates
                if count > 1:
                    same_srv_rate = 1.0 if service in ['http', 'ftp', 'smtp'] else 0.3
                    diff_srv_rate = 0.0 if service in ['http', 'ftp', 'smtp'] else 0.7
                    srv_diff_host_rate = 0.0 if count < 50 else 0.9
                else:
                    same_srv_rate = 1.0
                    diff_srv_rate = 0.0
                    srv_diff_host_rate = 0.0
                
                # Determine if this looks like a scan
                is_likely_scan = 1 if (count > 100 and duration == 0 and src_bytes == 0) else 0
                
                # Set hot and compromised based on failed logins
                hot_count = num_failed_logins * 2 if num_failed_logins > 0 else 0
                num_compromised = 1 if num_failed_logins > 3 else 0
                
                # Calculate destination host features
                dst_host_count = count
                dst_host_srv_count = max(1, int(count * 0.8))
                dst_host_same_srv_rate = same_srv_rate
                dst_host_diff_srv_rate = diff_srv_rate
                dst_host_same_src_port_rate = 0.0 if count > 100 else 1.0
                dst_host_srv_diff_host_rate = srv_diff_host_rate
                dst_host_serror_rate = serror_rate
                dst_host_srv_serror_rate = srv_serror_rate
                dst_host_rerror_rate = rerror_rate
                dst_host_srv_rerror_rate = srv_rerror_rate
                
                # Determine wrong fragments and urgent based on protocol
                wrong_fragment = 1 if (protocol_type == 'icmp' and count > 50) else 0
                urgent = 1 if (src_bytes > 100000 and duration < 5) else 0
                
                # Create complete feature vector with intelligent values
                manual_features = {
                    'duration': duration,
                    'protocol_type': protocol_type,
                    'service': service,
                    'flag': flag,
                    'src_bytes': src_bytes,
                    'dst_bytes': dst_bytes,
                    'land': 0,  # Rarely occurs
                    'wrong_fragment': wrong_fragment,
                    'urgent': urgent,
                    'hot': hot_count,
                    'num_failed_logins': num_failed_logins,
                    'logged_in': logged_in,
                    'num_compromised': num_compromised,
                    'root_shell': 1 if num_failed_logins > 4 else 0,
                    'su_attempted': 1 if num_failed_logins > 2 else 0,
                    'num_root': 1 if num_failed_logins > 3 else 0,
                    'num_file_creations': 0,
                    'num_shells': 0,
                    'num_access_files': 1 if num_failed_logins > 2 else 0,
                    'num_outbound_cmds': 0,
                    'is_host_login': 0,
                    'is_guest_login': 1 if logged_in == 0 and num_failed_logins > 0 else 0,
                    'count': count,
                    'srv_count': dst_host_srv_count,
                    'serror_rate': serror_rate,
                    'srv_serror_rate': srv_serror_rate,
                    'rerror_rate': rerror_rate,
                    'srv_rerror_rate': srv_rerror_rate,
                    'same_srv_rate': same_srv_rate,
                    'diff_srv_rate': diff_srv_rate,
                    'srv_diff_host_rate': srv_diff_host_rate,
                    'dst_host_count': dst_host_count,
                    'dst_host_srv_count': dst_host_srv_count,
                    'dst_host_same_srv_rate': dst_host_same_srv_rate,
                    'dst_host_diff_srv_rate': dst_host_diff_srv_rate,
                    'dst_host_same_src_port_rate': dst_host_same_src_port_rate,
                    'dst_host_srv_diff_host_rate': dst_host_srv_diff_host_rate,
                    'dst_host_serror_rate': dst_host_serror_rate,
                    'dst_host_srv_serror_rate': dst_host_srv_serror_rate,
                    'dst_host_rerror_rate': dst_host_rerror_rate,
                    'dst_host_srv_rerror_rate': dst_host_srv_rerror_rate
                }
                
                # Convert to DataFrame
                manual_df = pd.DataFrame([manual_features])
                
                # Encode categorical features
                for col in ['protocol_type', 'service', 'flag']:
                    if col in prep_obj['label_encoders']:
                        le = prep_obj['label_encoders'][col]
                        try:
                            manual_df[col] = le.transform(manual_df[col])
                        except:
                            # If value not seen in training, use most common
                            manual_df[col] = 0
                
                # Ensure column order matches training
                manual_df = manual_df[prep_obj['feature_names']]
                
                # Scale features
                manual_scaled = prep_obj['scaler'].transform(manual_df)
                
                # Predict
                prediction = model.predict(manual_scaled)
                prediction_proba = model.predict_proba(manual_scaled)
                
                # Display results
                st.markdown("---")
                st.subheader("🎯 Detection Results")
                
                result = prep_obj['le_target'].inverse_transform(prediction)[0]
                confidence = prediction_proba[0][prediction[0]]
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if result == 'normal':
                        st.success("### 🟢 NORMAL TRAFFIC")
                        st.metric("Classification", "Safe")
                    else:
                        st.error("### 🔴 ATTACK DETECTED")
                        st.metric("Classification", "Threat")
                
                with col2:
                    st.metric("Confidence Level", f"{confidence:.1%}")
                    if confidence > 0.9:
                        st.caption("Very High Confidence")
                    elif confidence > 0.7:
                        st.caption("High Confidence")
                    else:
                        st.caption("Moderate Confidence")
                
                with col3:
                    if result == 'normal':
                        st.info("**Action:** Monitor")
                        st.caption("Traffic appears legitimate")
                    else:
                        st.error("**Action:** Block & Investigate")
                        st.caption("Potential security threat")
                
                # Analysis
                st.markdown("---")
                st.subheader("📊 Traffic Analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Input Summary:**")
                    summary_data = {
                        "Parameter": ["Protocol", "Service", "Duration", "Data Sent", "Data Received", 
                                    "Failed Logins", "Logged In", "Connection Count"],
                        "Value": [protocol_type, service, f"{duration}s", f"{src_bytes} bytes", 
                                f"{dst_bytes} bytes", num_failed_logins, 
                                "Yes" if logged_in == 1 else "No", count]
                    }
                    st.dataframe(pd.DataFrame(summary_data), hide_index=True)
                
                with col2:
                    st.markdown("**Threat Indicators:**")
                    
                    indicators = []
                    
                    if num_failed_logins > 0:
                        indicators.append(f"⚠️ {num_failed_logins} failed login attempts (Brute Force)")
                    if src_bytes == 0 and dst_bytes == 0:
                        indicators.append("⚠️ No data transfer (possible probe)")
                    if count > 100:
                        indicators.append(f"⚠️ High connection count: {count} (possible scan)")
                    if flag in ['S0', 'REJ']:
                        indicators.append(f"⚠️ Failed connection flag: {flag}")
                    if duration == 0 and count > 50:
                        indicators.append("⚠️ Multiple instant connections")
                    if protocol_type == 'icmp' and count > 50:
                        indicators.append("⚠️ ICMP flood detected")
                    if serror_rate > 0.5:
                        indicators.append(f"⚠️ High error rate: {serror_rate:.1%}")
                    
                    if indicators:
                        for indicator in indicators:
                            st.markdown(indicator)
                    else:
                        st.success("✅ No obvious threat indicators")
                
                # Show calculated features for transparency
                with st.expander("🔍 View Calculated Features (Advanced)"):
                    st.markdown("**Derived Features from Your Input:**")
                    derived_data = {
                        "Feature": ["Error Rate", "Same Service Rate", "Different Service Rate", 
                                  "Hot Count", "Compromised", "Wrong Fragments"],
                        "Value": [f"{serror_rate:.2f}", f"{same_srv_rate:.2f}", f"{diff_srv_rate:.2f}",
                                hot_count, num_compromised, wrong_fragment]
                    }
                    st.dataframe(pd.DataFrame(derived_data), hide_index=True)
                
                # Log the detection
                st.markdown("---")
                st.subheader("📝 Detection Log")
                log_entry = pd.DataFrame({
                    'Timestamp': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                    'Mode': ['Manual Input'],
                    'Classification': [result.upper()],
                    'Confidence': [f"{confidence:.1%}"],
                    'Protocol': [protocol_type],
                    'Service': [service],
                    'Connections': [count],
                    'Action': ['Monitor' if result == 'normal' else 'Block & Investigate']
                })
                st.dataframe(log_entry, hide_index=True, use_container_width=True)
        
        # ====================================================================
        # MODE 2: RANDOM SIMULATION
        # ====================================================================
        
        elif detection_mode == "Random Simulation":
            st.subheader("🎲 Random Traffic Simulation")
            st.info("Click the button below to generate random network traffic and test the detection system.")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Generate random network traffic for simulation
                if st.button("Generate Random Network Traffic", type="primary"):
                    model = st.session_state.model
                    prep_obj = st.session_state.preprocessing_objects
                    
                    # Generate random traffic
                    random_traffic_scaled = model.generate_random_traffic(
                        prep_obj['feature_names'],
                        prep_obj['scaler']
                    )
                    
                    # Predict
                    prediction = model.predict(random_traffic_scaled)
                    prediction_proba = model.predict_proba(random_traffic_scaled)
                    
                    # Display results
                    st.subheader("Detection Results")
                    
                    result = prep_obj['le_target'].inverse_transform(prediction)[0]
                    confidence = prediction_proba[0][prediction[0]]
                    
                    if result == 'normal':
                        st.success(f"🟢 **Traffic Classification: NORMAL**")
                        st.metric("Confidence", f"{confidence:.2%}")
                    else:
                        st.error(f"🔴 **Traffic Classification: ATTACK DETECTED!**")
                        st.metric("Threat Level", f"{confidence:.2%}")
                        st.warning("⚠️ Recommended Action: Block traffic and investigate source")
                    
                    # Display feature importance for this prediction
                    st.subheader("Top Contributing Features")
                    feature_importance = pd.DataFrame({
                        'Feature': prep_obj['feature_names'],
                        'Importance': model.get_feature_importance()
                    }).sort_values('Importance', ascending=False).head(10)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.barplot(data=feature_importance, x='Importance', y='Feature', ax=ax)
                    ax.set_title("Top 10 Most Important Features")
                    st.pyplot(fig)
                    
                    # Log the detection
                    st.subheader("Detection Log")
                    log_entry = pd.DataFrame({
                        'Timestamp': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                        'Classification': [result],
                        'Confidence': [f"{confidence:.2%}"],
                        'Action': ['Monitor' if result == 'normal' else 'Block & Investigate']
                    })
                    st.dataframe(log_entry)
            
            with col2:
                st.info(
                    "**Random Mode**\n\n"
                    "This mode generates random network traffic parameters "
                    "to demonstrate how the detection system works.\n\n"
                    "🟢 Normal Traffic\n"
                    "🔴 Malicious Attack"
                )
        
        # ====================================================================
        # MODE 3: CONTINUOUS MONITORING
        # ====================================================================
        
        elif detection_mode == "Continuous Monitoring":
            st.subheader("📡 Continuous Monitoring Mode")
            st.info("Enable automatic threat detection with 5-second intervals. The system will continuously scan for threats.")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                if st.checkbox("🔴 Start Continuous Monitoring", key="continuous_monitor"):
                    model = st.session_state.model
                    prep_obj = st.session_state.preprocessing_objects
                    
                    status_placeholder = st.empty()
                    results_placeholder = st.empty()
                    
                    threat_count = 0
                    normal_count = 0
                    
                    for i in range(20):
                        random_traffic_scaled = model.generate_random_traffic(
                            prep_obj['feature_names'],
                            prep_obj['scaler']
                        )
                        prediction = model.predict(random_traffic_scaled)
                        result = prep_obj['le_target'].inverse_transform(prediction)[0]
                        
                        if result == 'normal':
                            normal_count += 1
                        else:
                            threat_count += 1
                        
                        with status_placeholder.container():
                            st.markdown(f"### Scan #{i+1} of 20")
                            if result == 'normal':
                                st.success(f"✅ Normal Traffic Detected")
                            else:
                                st.error(f"🚨 THREAT DETECTED!")
                        
                        with results_placeholder.container():
                            col_a, col_b, col_c = st.columns(3)
                            with col_a:
                                st.metric("Total Scans", i+1)
                            with col_b:
                                st.metric("Normal Traffic", normal_count)
                            with col_c:
                                st.metric("Threats Detected", threat_count)
                        
                        time.sleep(5)
                    
                    st.success("✅ Monitoring session completed!")
            
            with col2:
                st.warning(
                    "**Monitoring Active**\n\n"
                    "The system will perform 20 scans with 5-second intervals.\n\n"
                    "Total duration: ~100 seconds"
                )

# ============================================================================
# TAB 3: Model Performance
# ============================================================================

with tab3:
    st.header("Model Performance Metrics")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Please train the model first in the 'Dataset & Training' tab!")
    else:
        model = st.session_state.model
        test_data = st.session_state.test_data
        prep_obj = st.session_state.preprocessing_objects
        
        # Get evaluation results
        results = model.evaluate(test_data['X_test'], test_data['y_test'])
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Confusion Matrix
            st.subheader("Confusion Matrix")
            cm = results['confusion_matrix']
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                cm, 
                annot=True, 
                fmt='d', 
                cmap='Blues', 
                ax=ax,
                xticklabels=['Normal', 'Attack'],
                yticklabels=['Normal', 'Attack']
            )
            ax.set_title("Confusion Matrix")
            ax.set_ylabel("Actual")
            ax.set_xlabel("Predicted")
            st.pyplot(fig)
        
        with col2:
            # Classification Report
            st.subheader("Classification Report")
            report_df = pd.DataFrame(results['classification_report']).transpose()
            st.dataframe(report_df.style.format("{:.2f}"))
        
        # Feature Importance
        st.subheader("Feature Importance Analysis")
        feature_importance = pd.DataFrame({
            'Feature': prep_obj['feature_names'],
            'Importance': model.get_feature_importance()
        }).sort_values('Importance', ascending=False).head(15)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.barplot(
            data=feature_importance, 
            x='Importance', 
            y='Feature', 
            ax=ax, 
            palette='viridis'
        )
        ax.set_title("Top 15 Most Important Features for Threat Detection")
        st.pyplot(fig)

# ============================================================================
# TAB 4: About
# ============================================================================

with tab4:
    st.header("About This System")
    
    st.markdown("""
    ### 🛡️ Real-Time Cyber Threat Detection System
    
    This application demonstrates a machine learning-based approach to detecting 
    network intrusions and cyber threats in real-time.
    
    #### **Features:**
    - **Dataset**: NSL-KDD (Network Security Laboratory - Knowledge Discovery in Databases)
    - **Algorithm**: Random Forest Classifier
    - **Classification**: Binary (Normal Traffic vs Attack)
    - **Detection Modes**: Manual Input, Random Simulation, Continuous Monitoring
    
    #### **How It Works:**
    1. **Data Collection**: Uses the NSL-KDD dataset containing network connection records
    2. **Preprocessing**: Encodes categorical features and scales numerical features
    3. **Model Training**: Trains a Random Forest classifier with 100 decision trees
    4. **Detection**: Analyzes network traffic patterns to identify potential threats
    
    #### **Attack Types Detected:**
    - **DoS (Denial of Service)**: Overwhelm systems to make them unavailable
    - **Probe**: Scanning/reconnaissance to find vulnerabilities
    - **R2L (Remote to Local)**: Unauthorized remote access attempts
    - **U2R (User to Root)**: Privilege escalation attacks
    
    #### **Manual Input Parameters:**
    - **Duration**: Connection length in seconds
    - **Protocol**: TCP, UDP, or ICMP
    - **Service**: HTTP, FTP, SSH, etc.
    - **Bytes Sent/Received**: Amount of data transferred
    - **Failed Logins**: Number of authentication failures
    - **Connection Count**: Number of connections to same host
    
    #### **Technical Specifications:**
    - **Model**: Random Forest (100 estimators, max depth 20)
    - **Features**: 41 network traffic attributes
    - **Performance**: Typically achieves 95%+ accuracy on test data
    
    #### **Use Cases:**
    - Network security monitoring
    - Intrusion detection systems (IDS)
    - Security Operations Center (SOC) tools
    - Cybersecurity research and education
    
    ---
    
    **Dataset Source**: NSL-KDD Dataset from Canadian Institute for Cybersecurity
    
    **Note**: This is a demonstration system. In production environments, additional 
    features like model updates, alert systems, and integration with network infrastructure 
    would be required.
    """)
    
    st.info(
        "💡 **Tip**: Use Manual Input mode to test specific network scenarios and "
        "understand how different parameters affect threat detection."
    )

# ============================================================================
# Sidebar Status
# ============================================================================

st.sidebar.markdown("---")
st.sidebar.markdown("### System Status")
if st.session_state.model_trained:
    st.sidebar.success("🟢 Model Active")
else:
    st.sidebar.warning("🔴 Model Not Trained")
    
st.sidebar.markdown("---")
st.sidebar.markdown("**Developed with:**")
st.sidebar.markdown("- Streamlit")
st.sidebar.markdown("- Scikit-learn")
st.sidebar.markdown("- Random Forest Algorithm")