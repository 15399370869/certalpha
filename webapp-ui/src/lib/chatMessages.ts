import type { ChatMessage } from './api'
import { answerText } from '../lib/answerText'

export function conversationText(messages: ChatMessage[]): string {
  return messages.filter(m => m.role === 'user' || m.role === 'assistant')
    .map(m => `${m.role === 'user' ? '我' : 'AI'}：\n${m.role === 'assistant' ? answerText(m.text).text : m.text}`).join('\n\n')
}

export function lastQuestion(messages: ChatMessage[]): string {
  return [...messages].reverse().find(m => m.role === 'user')?.text ?? ''
}
