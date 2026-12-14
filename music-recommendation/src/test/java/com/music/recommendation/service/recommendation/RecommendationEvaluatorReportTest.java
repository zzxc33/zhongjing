package com.music.recommendation.service.recommendation;

import com.music.recommendation.entity.Song;
import com.music.recommendation.entity.UserSongInteraction;
import com.music.recommendation.repository.UserSongInteractionRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.anyCollection;
import static org.mockito.Mockito.*;

/**
 * 评估编排单元测试：验证时间切分、纯 ItemCF 对照行和响应元数据。
 * 不启动 Spring 事务，只验证编排与返回结构；真实回滚行为需 MySQL 集成验证。
 */
@ExtendWith(MockitoExtension.class)
class RecommendationEvaluatorReportTest {

    @Mock UserSongInteractionRepository interactionRepository;
    @Mock CollaborativeRecommender cfRecommender;
    @Mock AlsRecommender alsRecommender;
    @Mock ContentBasedRecommender cbRecommender;
    @Mock HybridRecommenderService hybridRecommender;
    @Mock VectorRecommender vectorRecommender;

    private RecommendationEvaluator evaluator;

    @BeforeEach
    void setUp() {
        evaluator = new RecommendationEvaluator(interactionRepository, cfRecommender,
                alsRecommender, cbRecommender, hybridRecommender, vectorRecommender);
    }

    @Test
    @DisplayName("evaluateAll - 输出纯 ItemCF 行与 splitMode/vectorAvailable/pureItemCf")
    void evaluateAll_reportsPureItemCfAndMetadata() {
        LocalDateTime base = LocalDateTime.of(2026, 1, 1, 10, 0);
        List<UserSongInteraction> interactions = new ArrayList<>();
        for (int i = 1; i <= 6; i++) {
            UserSongInteraction it = new UserSongInteraction();
            it.setId((long) i);
            it.setUserId(1L);
            it.setSongId(100L + i);
            it.setPlayCount(1);
            it.setLastPlayedAt(base.plusDays(i));
            interactions.add(it);
        }

        when(interactionRepository.findAll()).thenReturn(interactions);
        when(interactionRepository.deleteByIdIn(anyCollection())).thenReturn(1);
        when(vectorRecommender.isAvailable()).thenReturn(true);

        List<Song> songs = List.of(song(106L), song(105L), song(104L));
        when(cfRecommender.recommend(1L, 20)).thenReturn(songs);
        when(cfRecommender.recommendItemCfOnly(1L, 20)).thenReturn(songs);
        when(alsRecommender.recommend(1L, 20)).thenReturn(songs);
        when(cbRecommender.recommend(1L, 20)).thenReturn(songs);
        when(hybridRecommender.recommend(1L, 20)).thenReturn(songs);

        RecommendationEvaluator.EvaluationReport report = evaluator.evaluateAll();

        assertEquals("TIME_HOLDOUT_LAST_20PCT", report.splitMode);
        assertTrue(report.vectorAvailable);
        assertTrue(report.pureItemCf);
        assertEquals(1, report.testUsers);
        assertEquals(5, report.algorithms.size());
        assertTrue(report.algorithms.stream()
                .anyMatch(a -> a.algorithm.contains("纯 ItemCF")));
        verify(interactionRepository).deleteByIdIn(anyCollection());
        verify(cfRecommender).recommendItemCfOnly(1L, 20);
    }

    private Song song(long id) {
        Song s = new Song();
        s.setId(id);
        s.setTitle("song-" + id);
        s.setArtist("artist");
        return s;
    }
}
