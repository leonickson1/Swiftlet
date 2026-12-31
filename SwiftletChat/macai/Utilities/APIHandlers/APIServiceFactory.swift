//
//  APIServiceFactory.swift
//  macai
//
//  Created by Renat on 28.07.2024.
//  Swiftlet Chat: only the Swiftlet service and generic OpenAI-compatible servers remain.
//  Modified for Swiftlet Chat (see NOTICE).
//

import Foundation

class APIServiceFactory {
    static let session: URLSession = {
        let configuration = URLSessionConfiguration.default
        configuration.timeoutIntervalForRequest = AppConstants.requestTimeout
        configuration.timeoutIntervalForResource = AppConstants.requestTimeout
        return URLSession(configuration: configuration)
    }()

    static func createAPIService(
        config: APIServiceConfiguration,
        imageGenerationSupported: Bool? = nil
    ) -> APIService {
        switch config.name.lowercased() {
        case "swiftlet":
            return SwiftletHandler(config: config)
        default:
            // "chatgpt": any server that speaks the Chat Completions API.
            return ChatGPTHandler(config: config, session: session)
        }
    }
}
