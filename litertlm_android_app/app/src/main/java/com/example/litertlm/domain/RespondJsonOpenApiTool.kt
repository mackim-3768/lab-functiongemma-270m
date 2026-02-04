package com.example.litertlm.domain

import com.google.ai.edge.litertlm.Tool
import com.google.ai.edge.litertlm.ToolParam
import org.json.JSONObject

class RespondJsonToolSet(
    private val onToolCallJson: (String) -> Unit,
) {

    @Tool(description = "Return a structured JSON-like response with ok and message.")
    fun respondJson(
        @ToolParam(description = "Success flag") ok: Boolean,
        @ToolParam(description = "Human readable message") message: String,
    ): Map<String, Any> {
        val json = JSONObject()
            .put("ok", ok)
            .put("message", message)
            .toString()
        onToolCallJson(json)
        return mapOf("ack" to true)
    }
}
