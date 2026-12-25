
import streamlit as st


def page_header(title, description):
    st.title(title)
    st.caption(description)
    st.divider()


def section_header(title, description=None):
    st.subheader(title)

    if description:
        st.caption(description)


def display_kpis(metrics):

    columns = st.columns(len(metrics))

    for column, metric in zip(columns, metrics):

        with column:
            st.metric(
                label=metric["label"],
                value=metric["value"],
                delta=metric.get("delta")
            )


def display_status(message, status="info"):

    if status == "success":
        st.success(message)

    elif status == "warning":
        st.warning(message)

    elif status == "error":
        st.error(message)

    else:
        st.info(message)


def display_dataframe(data, title=None):

    if title:
        st.subheader(title)

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )
