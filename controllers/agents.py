from flask import request, jsonify
from agents.index import conversation_agent as conversation_agent_response


def conversation_agent_controller():
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                "response": "No data provided",
                "status": "error",
                "code": 400
            }), 400
        
        query = data.get("query")
        if not query:
            return jsonify({
                "response": "Query field is required",
                "status": "error",
                "code": 400
            }), 400
        
        response = conversation_agent_response(query)
        return jsonify({
            "response": response,
            "status": "success",
            "code": 200
        }), 200
    
    except Exception as e:
        print(f"Error in conversation_agent_controller: {e}")
        return jsonify({
            "response": f"Error processing request: {str(e)}",
            "status": "error",
            "code": 500
        }), 500
