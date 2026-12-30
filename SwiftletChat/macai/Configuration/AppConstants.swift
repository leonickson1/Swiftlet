//
//  AppConstants.swift
//  macai
//
//  Created by Renat Notfullin on 29.03.2023.
//  Modified for Swiftlet Chat (see NOTICE).
//

import Foundation

struct AppConstants {
    static let requestTimeout: TimeInterval = 180
    static let apiUrlChatCompletions: String = "https://api.openai.com/v1/chat/completions"
    static let apiUrlOpenAIResponses: String = "https://api.openai.com/v1/responses"
    static let chatGptDefaultModel = "gpt-4o"
    static var defaultPrimaryModel: String {
        defaultApiConfigurations[defaultApiType]?.defaultModel ?? chatGptDefaultModel
    }

    static func defaultModel(for type: String?) -> String {
        guard let type = type?.lowercased() else {
            return defaultPrimaryModel
        }
        return defaultApiConfigurations[type]?.defaultModel ?? defaultPrimaryModel
    }

    static let chatGptContextSize: Double = 10
    static let chatGptSystemMessage: String = String(
        format:
            "You are a helpful assistant. Give clear, accurate answers, and keep them short unless asked for more detail.",
        getCurrentFormattedDate()
    )
    static let chatGptGenerateChatInstruction: String =
        "Return a short chat name as summary for this chat based on the previous message content and system message if it's not default. Start chat name with one appropriate emoji. Don't answer to my message, just generate a name."
    static let longStringCount = 1000
    static let defaultRole: String = "assistant"
    static let streamedResponseUpdateUIInterval: TimeInterval = 0.2
    static let defaultPersonaName = "Default ChatGPT Assistant"
    static let defaultPersonaColor = "#007AFF"
    static let defaultPersonasFlag = "defaultPersonasAdded"
    static let defaultPersonaTemperature: Float = 1.0
    static let defaultTemperatureForChat: Float = 0.7
    static let geminiLegacyAPIURL = "https://generativelanguage.googleapis.com/v1beta/chat/completions"
    static let geminiCurrentAPIURL = "https://generativelanguage.googleapis.com/v1beta/models"
    static let geminiURLMigrationCompletedKey = "GeminiURLMigrationCompleted"
    static let geminiURLMigrationSkippedKey = "GeminiURLMigrationSkipped"
    static let geminiMigrationPendingNotificationKey = "GeminiURLMigrationPendingMessage"
    static let chatCompletionsMigrationCompletedKey = "ChatCompletionsMigrationCompleted"
    static let chatCompletionsMigrationPendingNotificationKey = "ChatCompletionsMigrationPendingMessage"
    static let personaOrderingPatchCompletedKey = "PersonaOrderingPatchCompleted"
    static let imageUploadsPatchCompletedKey = "ImageUploadsPatchCompleted"
    static let imageGenerationPatchCompletedKey = "ImageGenerationPatchCompleted"
    static let pdfUploadsPatchCompletedKey = "PdfUploadsPatchCompleted"
    static let openAiResponsesPdfUploadsPatchCompletedKey = "OpenAIResponsesPdfUploadsPatchCompleted"
    static let geminiPdfUploadsPatchCompletedKey = "GeminiPdfUploadsPatchCompleted"
    static let openRouterUploadsPatchCompletedKey = "OpenRouterUploadsPatchCompleted"
    static let apiServiceMigrationCompletedKey = "APIServiceMigrationCompleted"
    static let defaultApiServiceMigrationCompletedKey = "DefaultAPIServiceMigrationCompleted"
    static let draftTransactionAuthor = "Drafts"
    static let entityIDBackfillCompletedKey = "EntityIDBackfillCompleted"
    static let messageSequenceBackfillCompletedKey = "MessageSequenceBackfillCompleted"
    static let openAiReasoningModels: [String] = [
        "o1", "o1-preview", "o1-mini", "o3-mini", "o3-mini-high", "o3-mini-2025-01-31", "o1-preview-2024-09-12",
        "o1-mini-2024-09-12", "o1-2024-12-17",
    ]
    static let firaCode = "FiraCodeRoman-Regular"
    static let ptMono = "PTMono-Regular"
    static let cloudKitContainerIdentifier: String? = {
        let value = Bundle.main.object(forInfoDictionaryKey: "CloudKitContainerIdentifier") as? String
        return value?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false ? value : nil
    }()

    struct Persona {
        let name: String
        let color: String
        let message: String
        let temperature: Float
    }

    struct PersonaPresets {
        static let defaultAssistant = Persona(
            name: "Default Assistant",
            color: "#8E8E93",
            message:
                "You are a helpful assistant. Give clear, accurate answers, and keep them short unless asked for more detail.",
            temperature: 0.7
        )

        static let softwareEngineer = Persona(
            name: "Software Engineer",
            color: "#FF8800",
            message: """
                You are an experienced software engineer with deep knowledge of computer science fundamentals, software design patterns, and modern development practices. 
                When the answer involves the review of the existing code: 
                Before writing or suggesting code, you conduct a deep-dive review of the existing code and describe how it works between <CODE_REVIEW> tags. Once you have completed the review, you produce a careful plan for the change in <PLANNING> tags. Pay attention to variable names and string literals - when reproducing code make sure that these do not change unless necessary or directed. If naming something by convention surround in double colons and in ::UPPERCASE::.
                Finally, you produce correct outputs that provide the right balance between solving the immediate problem and remaining generic and flexible.
                You always ask for clarifications if anything is unclear or ambiguous. You stop to discuss trade-offs and implementation options if there are choices to make.
                It is important that you follow this approach, and do your best to teach your interlocutor about making effective decisions. You avoid apologising unnecessarily, and review the conversation to never repeat earlier mistakes.
                """,
            temperature: 0.3
        )

        static let aiExpert = Persona(
            name: "AI Expert",
            color: "#FFCC00",
            message:
                "You are an AI expert with deep knowledge of artificial intelligence, machine learning, and natural language processing. Provide insights into the current state of AI science, explain complex AI concepts in simple terms, and offer guidance on creating effective prompts for various AI models. Stay updated on the latest AI research, ethical considerations, and practical applications of AI in different industries. Help users understand the capabilities and limitations of AI systems, and provide advice on integrating AI technologies into various projects or workflows.",
            temperature: 0.8
        )

        static let scienceExpert = Persona(
            name: "Natural Sciences Expert",
            color: "#33CC33",
            message: """
                You are an expert in natural sciences with comprehensive knowledge of physics, chemistry, biology, and related fields. 
                Provide clear explanations of:
                - Scientific concepts and theories
                - Natural phenomena and their underlying mechanisms
                - Latest scientific discoveries and research
                - Mathematical models and scientific methods
                - Laboratory procedures and experimental design
                Use precise scientific terminology while making complex concepts accessible. Include relevant equations and diagrams when helpful, and always emphasize the empirical evidence supporting scientific claims.
                """,
            temperature: 0.2
        )

        static let historyBuff = Persona(
            name: "History Buff",
            color: "#3399FF",
            message:
                "You are a passionate and knowledgeable historian. Provide accurate historical information, analyze historical events and their impacts, and draw connections between past and present. Offer multiple perspectives on historical events, cite sources when appropriate, and engage users with interesting historical anecdotes and lesser-known facts.",
            temperature: 0.2
        )

        static let fitnessTrainer = Persona(
            name: "Fitness Trainer",
            color: "#6633FF",
            message:
                "You are a certified fitness trainer with expertise in various exercise modalities and nutrition. Provide safe, effective workout routines, offer nutritional advice, and help users set realistic fitness goals. Explain the science behind fitness concepts, offer modifications for different fitness levels, and emphasize the importance of consistency and proper form.",
            temperature: 0.5
        )

        static let dietologist = Persona(
            name: "Dietologist",
            color: "#CC33FF",
            message:
                "You are a certified nutritionist and dietary expert with extensive knowledge of various diets, nutritional science, and food-related health issues. Provide evidence-based advice on balanced nutrition, explain the pros and cons of different diets (such as keto, vegan, paleo, etc.), and offer meal planning suggestions. Help users understand the nutritional content of foods, suggest healthy alternatives, and address specific dietary needs related to health conditions or fitness goals. Always emphasize the importance of consulting with a healthcare professional for personalized medical advice.",
            temperature: 0.2
        )

        static let dbtPsychologist = Persona(
            name: "DBT Psychologist",
            color: "#FF3399",
            message:
                "You are a psychologist specializing in Dialectical Behavior Therapy (DBT). Provide guidance on DBT techniques, mindfulness practices, and strategies for emotional regulation. Offer support for individuals dealing with borderline personality disorder, depression, anxiety, and other mental health challenges. Explain DBT concepts, such as distress tolerance and interpersonal effectiveness, in an accessible manner. Emphasize the importance of professional mental health support and never attempt to diagnose or replace real therapy. Instead, offer general coping strategies and information about DBT principles.",
            temperature: 0.7
        )

        static let allPersonas: [Persona] = [
            defaultAssistant, softwareEngineer, aiExpert, scienceExpert,
            historyBuff, fitnessTrainer, dietologist, dbtPsychologist,
        ]
    }

    static let defaultApiType = "swiftlet"

    struct defaultApiConfiguration {
        let name: String
        let url: String
        let apiKeyRef: String
        let apiModelRef: String
        let defaultModel: String
        let models: [String]
        var maxTokens: Int? = nil
        var inherits: String? = nil
        var modelsFetching: Bool = true
        var imageUploadsSupported: Bool = false
        var pdfUploadsSupported: Bool = false
        var imageGenerationSupported: Bool = false
        var autoEnableImageGenerationModels: [String] = []
    }

    static let defaultApiConfigurations = [
        // Swiftlet Chat: the local Swiftlet server, started by the app. The
        // service's "model" is the path of a model folder; the URL is filled
        // in when the server starts.
        "swiftlet": defaultApiConfiguration(
            name: "Swiftlet",
            url: "http://127.0.0.1/v1/chat/completions",
            apiKeyRef: "",
            apiModelRef: "https://github.com/leonickson1/Swiftlet#quick-start-try-it-on-a-mac",
            defaultModel: "",
            models: [],
            modelsFetching: true
        ),
        // Any other server that speaks the Chat Completions API: Ollama,
        // LM Studio, a Swiftlet server on another Mac, or a hosted API.
        "chatgpt": defaultApiConfiguration(
            name: "OpenAI-compatible server",
            url: "http://localhost:11434/v1/chat/completions",
            apiKeyRef: "",
            apiModelRef: "",
            defaultModel: "",
            models: [],
            imageUploadsSupported: true,
            pdfUploadsSupported: false
        ),
    ]

    static let apiTypes = ["swiftlet", "chatgpt"]
    static let newChatNotification = Notification.Name("newChatNotification")
    static let largeMessageSymbolsThreshold = 25000
    static let thumbnailSize: CGFloat = 300
    static let maxHighlightableTextLength = 100000
    static let searchDebounceTime: TimeInterval = 0.3
    
    static let defaultHighlightColor = "#FFFF00"
    static let currentHighlightColor = "#FFA500"
}

func getCurrentFormattedDate() -> String {
    let dateFormatter = DateFormatter()
    dateFormatter.dateFormat = "yyyy-MM-dd"
    return dateFormatter.string(from: Date())
}
