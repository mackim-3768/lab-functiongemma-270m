package com.example.litertlm.data

import android.app.Application
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.LogSeverity
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ToolManager
import com.example.litertlm.domain.RespondJsonToolSet
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import java.io.File

class LiteRtLmRepositoryImpl(
    private val app: Application,
    private val toolSet: RespondJsonToolSet,
) : LiteRtLmRepository {

    private val tag = "LiteRTLM"

    private var engine: Engine? = null
    private var conversation: Conversation? = null
    private var currentModelPath: String? = null

    @Synchronized
    private fun ensureInitialized(modelPath: String) {
        requireModelExists(modelPath)
        if (isReadyFor(modelPath)) return
        close()
        Engine.setNativeMinLogSeverity(LogSeverity.INFO)
        engine = createEngine(modelPath)
        conversation = createConversation(requireNotNull(engine))
        currentModelPath = modelPath
    }

    private fun requireModelExists(modelPath: String) {
        if (!File(modelPath).exists()) throw IllegalStateException("model not found: $modelPath")
    }

    private fun isReadyFor(modelPath: String): Boolean {
        return engine != null && conversation != null && currentModelPath == modelPath
    }

    private fun createEngine(modelPath: String): Engine {
        val cfg = EngineConfig(modelPath = modelPath, backend = Backend.CPU, cacheDir = app.cacheDir.absolutePath)
        val e = Engine(cfg)
        Log.d(tag, "engine.initialize start")
        e.initialize()
        Log.d(tag, "engine.initialize done")
        return e
    }

    private fun createConversation(engine: Engine): Conversation {
        val toolsDescription = ToolManager(listOf(toolSet)).getToolsDescription().toString()
        Log.d(tag, "tools_description=$toolsDescription")

        val systemPreamble =
            "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2026-02-04T22:00:00\n" +
                "Day of week is Wednesday\n" +
                "You are a model that can do function calling with the following functions"

        val cfg = ConversationConfig(
            systemMessage = Message.of(systemPreamble),
            tools = listOf(toolSet),
            samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0, seed = 0),
        )
        return engine.createConversation(cfg)
    }

    override fun generate(modelPath: String, prompt: String): Flow<String> {
        ensureInitialized(modelPath)
        val conv = requireNotNull(conversation)
        return flow {
            val responseMessage = conv.sendMessage(Message.of(prompt))
            val responseText = responseMessage.contents.toString()
            Log.d(tag, "response_has_start_function_call=${responseText.contains("<start_function_call>")}")
            Log.d(tag, "response_has_call_prefix=${responseText.contains("call:")}")
            emit(responseText)
        }
    }

    @Synchronized
    override fun close() {
        try {
            conversation?.close()
        } catch (e: Exception) {
            Log.w(tag, "conversation close failed", e)
        }
        conversation = null

        try {
            engine?.close()
        } catch (e: Exception) {
            Log.w(tag, "engine close failed", e)
        }
        engine = null
        currentModelPath = null
    }
}
