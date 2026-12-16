import streamlit as st
import requests
from api_client import get_data, post_data
import pandas as pd
import plotly.express as px
from uuid import UUID
from predictive_maintenance_page import show_predictive_maintenance
# 1. Page configuration

st.set_page_config(
    page_title="Fleet Maintenance AI",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded"
)


# 2. Sidebar navigation

with st.sidebar:

    st.title("🚛 Fleet Maintenance AI")

    st.caption("Intelligent Fleet Management")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "AI Assistant",
            "Fleet Records",
            "Predictive Maintenance",
            "System Status"
        ]
    )

    conversation_controls = st.container()

    st.divider()

    st.caption("Version 8.0")

    st.info(
        "This application uses synthetic fleet data "
        "and reference documents."
    )


# 3. Dashboard page

if page == "Dashboard":

    st.title("Fleet Overview")

    st.caption(
        "Monitor fleet performance and operational status."
    )

    st.button("Refresh dashboard")

    try:

        summary = get_data("/fleet/summary")

    except requests.RequestException:

        st.error("Unable to retrieve fleet data.")

        st.info("Make sure the FastAPI backend is running.")

        st.stop()

    # Operational KPIs

    st.subheader("Operational Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Trucks",
        summary["total_trucks"]
    )

    col2.metric(
        "Active Trucks",
        summary["active_trucks"]
    )

    col3.metric(
        "Under Maintenance",
        summary["under_maintenance"]
    )

    col4.metric(
        "Awaiting Inspection",
        summary["awaiting_inspection"]
    )

    st.divider()

    # Performance KPIs

    st.subheader("Fleet Performance")

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "Fleet Availability",
        f"{summary['availability_pct']:.1f}%"
    )

    col6.metric(
        "Fuel Efficiency",
        f"{summary['fleet_efficiency_kmpl']:.2f} km/L"
    )

    col7.metric(
        "Total Distance",
        f"{summary['total_distance_km']:,.0f} km"
    )

    col8.metric(
        "Total Fuel",
        f"{summary['total_fuel_litres']:,.0f} L"
    )

    st.divider()
    # Fleet analytics charts

    st.subheader("Fleet Analytics")

    try:

        fuel_records = get_data("/fleet/fuel-efficiency")

    except requests.RequestException:

        st.error("Unable to retrieve fuel efficiency data.")
        st.stop()

    fuel_df = pd.DataFrame(fuel_records)

    chart_col1, chart_col2 = st.columns([3, 2])

    # Fuel efficiency bar chart

    with chart_col1:

        st.subheader("Fuel Efficiency by Truck")

        if not fuel_df.empty:

            fig = px.bar(
                fuel_df,
                x="efficiency_kmpl",
                y="truck_id",
                orientation="h",
                color="efficiency_kmpl",
                color_continuous_scale="Blues",
                text="efficiency_kmpl",
                hover_data=["model"],
                labels={
                    "efficiency_kmpl": "Fuel Efficiency (km/L)",
                    "truck_id": "Truck ID"
                }
            )

            fig.update_traces(
                texttemplate="%{text:.2f}",
                textposition="outside"
            )

            fig.update_layout(
                yaxis={
                    "categoryorder": "total ascending"
                },
                coloraxis_showscale=False,
                height=350
            )

            fig.update_xaxes(
                rangemode="tozero",
                range=[
                    0,
                    fuel_df["efficiency_kmpl"].max() * 1.2
                ]
            )

            st.plotly_chart(fig, width="stretch")

        else:

            st.info("No fuel records available.")

    # Fleet status donut chart

    with chart_col2:

        st.subheader("Fleet Status Distribution")

        status_df = pd.DataFrame({
            "Status": [
                "Active",
                "Under maintenance",
                "Awaiting inspection"
            ],
            "Count": [
                summary["active_trucks"],
                summary["under_maintenance"],
                summary["awaiting_inspection"]
            ]
        })

        fig = px.pie(
            status_df,
            names="Status",
            values="Count",
            hole=0.55,
            color="Status",
            color_discrete_map={
                "Active": "#22c55e",
                "Under maintenance": "#f59e0b",
                "Awaiting inspection": "#3b82f6"
            }
        )

        fig.update_traces(
            textinfo="percent+value"
        )

        fig.update_layout(
            height=350,
            legend=dict(
                orientation="h",
                y=-0.15
            )
        )

        st.plotly_chart(fig, width="stretch")

    st.divider()

    # Detailed fleet performance table

    st.subheader("Fleet Performance Details")

    if not fuel_df.empty:

        display_df = fuel_df.rename(columns={
            "truck_id": "Truck ID",
            "model": "Model",
            "total_distance": "Distance (km)",
            "total_fuel": "Fuel (L)",
            "efficiency_kmpl": "Efficiency (km/L)"
        })

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True
        )
        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            label="Download Fleet Performance CSV",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name="fleet_performance.csv",
            mime="text/csv"
        )

    else:

        st.info("No fleet performance records available.")

    st.divider()

    st.caption(
        "Source: Synthetic fleet records | SQLite database"
    )


# 4. AI Assistant page

elif page == "AI Assistant":

    st.title("Truck Maintenance AI Assistant")

    st.caption(
        "Ask questions about maintenance, fleet records "
        "and fuel efficiency."
    )

    # Initialize session state

    if "messages" not in st.session_state:

        st.session_state.messages = []

    if "session_id" not in st.session_state:

        st.session_state.session_id = None

    # Conversation management

    with conversation_controls:

        st.divider()

        st.subheader("Conversation")

        st.caption("Manage your AI chat sessions here.")

        if st.button("New Conversation", width="stretch"):

            st.session_state.messages = []
            st.session_state.session_id = None

            st.rerun()

        if st.session_state.session_id:

            st.caption("Current Session ID")

            st.code(
                st.session_state.session_id,
                language=None
            )

        else:

            st.caption("New conversation")

        with st.expander("Resume Conversation"):

            previous_session = st.text_input(
                "Enter session ID"
            )

            if st.button("Resume Session"):

                try:

                    valid_session = str(
                        UUID(previous_session.strip())
                    )

                    st.session_state.session_id = valid_session

                    st.session_state.messages = []

                    st.rerun()

                except ValueError:

                    st.error("Invalid session ID.")

    # Display existing conversation

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Accept user input

    question = st.chat_input(
        "Ask a question about your fleet...",
        max_chars=2000
    )

    if question and question.strip():

        question = question.strip()

        # Display user message

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        # Prepare API request

        payload = {
            "question": question,
            "session_id": st.session_state.session_id
        }

        # Generate assistant response

        with st.chat_message("assistant"):

            with st.spinner("Analyzing your question..."):

                try:

                    response = post_data(
                        "/chat",
                        payload
                    )

                    answer = response["answer"]

                    st.session_state.session_id = (
                        response["session_id"]
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                    st.rerun()

                except requests.RequestException:

                    st.error(
                        "Unable to retrieve an AI response. "
                        "Check the backend connection "
                        "and try again."
                    )


# 5. Fleet Records page

elif page == "Fleet Records":

    st.title("Fleet Records")

    st.caption(
        "Explore truck details and maintenance history."
    )

    selected_status = st.selectbox(
        "Filter by fleet status",
        [
            "All Trucks",
            "Active",
            "Under maintenance",
            "Awaiting inspection"
        ]
    )

    try:

        if selected_status == "All Trucks":

            trucks = []

            for status in [
                "Active",
                "Under maintenance",
                "Awaiting inspection"
            ]:

                records = get_data(
                    "/fleet/trucks",
                    params={"status": status}
                )

                trucks.extend(records)

        else:

            trucks = get_data(
                "/fleet/trucks",
                params={"status": selected_status}
            )

    except requests.RequestException:

        st.error("Unable to retrieve fleet records.")
        st.stop()

    if not trucks:

        st.info("No trucks found.")
        st.stop()

    truck_df = pd.DataFrame(trucks)

    truck_df = truck_df.sort_values("truck_id")

    st.subheader("Fleet Inventory")

    st.caption(f"Showing {len(truck_df)} truck(s)")

    st.dataframe(
        truck_df.rename(columns={
            "truck_id": "Truck ID",
            "model": "Model",
            "manufacture_year": "Manufacture Year",
            "status": "Status"
        }),
        width="stretch",
        hide_index=True
    )

    st.divider()

    # Truck selection

    st.subheader("Truck Details")

    selected_truck = st.selectbox(
        "Select a truck",
        truck_df["truck_id"].tolist()
    )

    truck = truck_df[
        truck_df["truck_id"] == selected_truck
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric("Truck ID", truck["truck_id"])

    col2.metric("Model", truck["model"])

    col3.metric(
        "Manufacture Year",
        int(truck["manufacture_year"])
    )

    status = truck["status"]

    if status == "Active":

        st.success(f"Current Status: {status}")

    else:

        st.warning(f"Current Status: {status}")

    st.divider()

    # Maintenance history

    st.subheader("Maintenance History")

    try:

        history = get_data(
            f"/fleet/trucks/{selected_truck}"
            "/maintenance-history"
        )

    except requests.RequestException:

        st.error("Unable to retrieve maintenance history.")
        st.stop()

    if history:

        history_df = pd.DataFrame(history)

        latest = history[0]

        st.markdown("#### Latest Service Record")

        st.write("**Service Date:**", latest["service_date"])

        st.write("**Reported Issue:**", latest["issue"])

        st.write("**Service Status:**", latest["status"])

        st.markdown("#### Complete Service History")

        st.dataframe(
            history_df.rename(columns={
                "truck_id": "Truck ID",
                "service_date": "Service Date",
                "issue": "Reported Issue",
                "status": "Service Status"
            }),
            width="stretch",
            hide_index=True
        )

    else:

        st.info("No maintenance history available.")

    st.caption("Source: Synthetic fleet SQLite database")

elif page == "Predictive Maintenance":
    show_predictive_maintenance()

# 6. System Status page

elif page == "System Status":

    st.title("System Status")

    st.caption(
        "Monitor application health and dependencies."
    )

    st.button("Refresh status")

    # Check backend connectivity

    try:

        health = get_data("/health")

        if health["status"] == "healthy":

            st.success("FastAPI backend is online.")

    except requests.RequestException:

        st.error("Cannot connect to the FastAPI backend.")

        st.info(
            "Make sure the FastAPI server is running "
            "on port 8000."
        )

        st.stop()

    # Check application readiness

    st.subheader("Dependency Status")

    try:

        readiness = get_data("/ready")

    except requests.HTTPError as e:

        if e.response.status_code == 503:

            readiness = e.response.json()["detail"]

        else:

            st.error("Readiness check failed.")
            st.stop()

    except requests.RequestException:

        st.error("Unable to retrieve system readiness.")
        st.stop()

    if readiness["status"] == "ready":

        st.success("All application dependencies are ready.")

    else:

        st.warning("Some dependencies are unavailable.")

    for component, status in readiness["checks"].items():

        name = component.replace("_", " ").title()

        if status in ["ready", "configured"]:

            st.success(f"{name}: {status.upper()}")

        else:

            st.error(f"{name}: {status.upper()}")