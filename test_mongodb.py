
import streamlit as st
from pymongo import MongoClient

st.set_page_config(page_title="SenzSafe MongoDB Test")

st.title("SenzSafe - MongoDB Connection Test")

@st.cache_resource
def get_mongodb_client():
    uri = st.secrets["MONGODB_URI"]

    client = MongoClient(
        uri,
        serverSelectionTimeoutMS=10000
    )

    # Verify that Atlas is reachable
    client.admin.command("ping")

    return client


try:
    client = get_mongodb_client()

    # Select the SenzSafe database
    db = client["senzsafe_db"]

    st.success("MongoDB Atlas connected successfully!")

    st.write("Database name:", db.name)

    # Create a temporary test record
    test_collection = db["connection_tests"]

    result = test_collection.insert_one({
        "message": "SenzSafe MongoDB connection successful"
    })

    st.success("Test record inserted successfully!")

    st.write("Test record ID:", str(result.inserted_id))

    # Read the record back
    record = test_collection.find_one({
        "_id": result.inserted_id
    })

    st.write("Retrieved record:", record["message"])

except Exception as e:
    st.error("MongoDB connection failed.")
    st.exception(e)
